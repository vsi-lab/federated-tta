if __package__:
    from .protocol import new_run, options
else:
    from protocol import new_run, options

import os, json, copy, random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm import tqdm


# -----------------------------
# Utils
# -----------------------------
SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_torch_save(state, path):
    """
    Save checkpoint atomically to avoid partial/corrupted files.
    Writes to path.tmp then renames.
    """
    tmp = path + ".tmp"
    torch.save(state, tmp)
    # flush file contents
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


# -----------------------------
# Model / Data
# -----------------------------
def build_model(device):
    # CIFAR-10: tweak stem for 32x32 (3x3 conv, no maxpool)
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(device)


def get_cifar10_client_loaders(num_clients=3, batch_size=128, root="./data"):
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    dataset = torchvision.datasets.CIFAR10(
        root=root, train=True, download=True, transform=transform
    )

    indices = np.random.permutation(len(dataset))
    splits = np.array_split(indices, num_clients)

    loaders = []
    sizes = []
    for s in splits:
        subset = Subset(dataset, s.tolist())
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        loaders.append(loader)
        sizes.append(len(subset))

    return loaders, sizes


def get_fog_loader(batch_size=100):
    """
    CIFAR-10-C fog corruption loader.
    Expects:
      CIFAR-10-C/fog.npy
      CIFAR-10-C/labels.npy
    """
    data = np.load("CIFAR-10-C/fog.npy")       # (50000, 32, 32, 3)
    labels = np.load("CIFAR-10-C/labels.npy")  # (50000,)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    # convert to torch tensors
    x = torch.stack([transform(img) for img in data])
    y = torch.tensor(labels, dtype=torch.long)

    ds = TensorDataset(x, y)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return loader


# -----------------------------
# Train / Eval
# -----------------------------
def train_one_epoch(model, loader, device, lr=0.01):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

    total_loss = 0.0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        bs = targets.size(0)
        total_loss += loss.item() * bs
        total += bs

    return total_loss / max(total, 1)


@torch.no_grad()
def eval_fog(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    correct = 0
    total = 0
    total_loss = 0.0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        outputs = model(inputs)
        loss = criterion(outputs, targets)

        bs = targets.size(0)
        total_loss += loss.item() * bs
        total += bs
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()

    acc = 100.0 * correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss


# -----------------------------
# FedAvg
# -----------------------------
def fedavg(global_state, client_states, client_sizes):
    new_state = copy.deepcopy(global_state)
    total = float(sum(client_sizes))

    for k in new_state.keys():
        new_state[k] = sum(
            (client_states[i][k].float() * (client_sizes[i] / total))
            for i in range(len(client_states))
        ).type_as(new_state[k])

    return new_state


# -----------------------------
# Main
# -----------------------------
def main():
    args = options()
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    num_clients = 3
    rounds = args.rounds
    save_every = 5

    run = new_run("fedavg")
    print("Run directory:", run)

    client_loaders, client_sizes = get_cifar10_client_loaders(num_clients)
    fog_loader = get_fog_loader()

    global_model = build_model(device)
    global_model.load_state_dict(torch.load("cifar10_resnet18.pth", map_location=device))
    global_state = copy.deepcopy(global_model.state_dict())

    metrics_path = os.path.join(run, "metrics.jsonl")

    for r in range(1, rounds + 1):
        # Evaluation consumes different amounts of RNG across methods.
        set_seed(SEED + r)
        client_states = []
        client_losses = []

        for c in range(num_clients):
            model = build_model(device)
            model.load_state_dict(global_state)

            losses = [
                train_one_epoch(model, client_loaders[c], device, lr=args.lr)
                for _ in range(args.local_epochs)
            ]
            loss = sum(losses) / len(losses)

            client_losses.append(loss)
            client_states.append(copy.deepcopy(model.state_dict()))

        global_state = fedavg(global_state, client_states, client_sizes)
        global_model.load_state_dict(global_state)

        fog_acc, fog_loss = eval_fog(global_model, fog_loader, device)

        ckpt = None
        if (r % save_every == 0) or (r == rounds):
            ckpt = f"{run}/round_{r:03d}.pth"
            atomic_torch_save(global_state, ckpt)

        log = {
            "round": r,
            "local_epochs": args.local_epochs,
            "lr": args.lr,
            "seed": SEED,
            "fog_acc": fog_acc,
            "fog_loss": fog_loss,
            "client_loss": client_losses,
            "checkpoint": ckpt,
        }

        print(f"[FedAvg Round {r:03d}] fog_acc={fog_acc:.2f}%")

        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

    print("FedAvg complete. Metrics:", metrics_path)


if __name__ == "__main__":
    main()
