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

############################################
# Utilities
############################################

def atomic_torch_save(state, path):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)

SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

############################################
# Model
############################################

def build_model(device):
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = nn.Identity()
    return model.to(device)

############################################
# Data
############################################

def get_cifar10_client_loaders(
    num_clients=3, batch_size=128, root="./data"
):
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616),
        ),
    ])

    dataset = torchvision.datasets.CIFAR10(
        root=root, train=True, download=True, transform=transform
    )

    indices = np.random.permutation(len(dataset))
    splits = np.array_split(indices, num_clients)

    loaders, sizes = [], []
    for s in splits:
        subset = Subset(dataset, s.tolist())
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True,
        )
        loaders.append(loader)
        sizes.append(len(subset))

    return loaders, sizes


def get_fog_loader(batch_size=100):
    data = np.load("CIFAR-10-C/fog.npy")
    labels = np.load("CIFAR-10-C/labels.npy")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616),
        ),
    ])

    data = torch.stack([transform(img) for img in data])
    labels = torch.tensor(labels, dtype=torch.long)

    dataset = TensorDataset(data, labels)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

############################################
# Training / Evaluation
############################################

def train_one_epoch(model, loader, device, lr=0.01):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=5e-4,
    )

    total_loss = 0.0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        total += y.size(0)

    return total_loss / max(total, 1)


def fedavg(global_state, client_states, client_sizes):
    new_state = {}
    total = sum(client_sizes)

    for k in global_state.keys():
        new_state[k] = sum(
            client_states[i][k] * (client_sizes[i] / total)
            for i in range(len(client_states))
        ).type_as(global_state[k])

    return new_state


def eval_fog(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    correct, total, total_loss = 0, 0, 0.0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            out = model(x)
            loss = criterion(out, y)

            total_loss += loss.item() * y.size(0)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    acc = 100.0 * correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss

############################################
# Tent-style TTA
############################################

def configure_tent(model):
    model.train()
    for p in model.parameters():
        p.requires_grad = False
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.weight.requires_grad = True
            m.bias.requires_grad = True
    return model


def tent_adapt(model, x, optimizer):
    optimizer.zero_grad(set_to_none=True)
    out = model(x)
    loss = -(out.softmax(dim=1) * out.log_softmax(dim=1)).sum(dim=1).mean()
    loss.backward()
    optimizer.step()


def eval_fog_with_tent(
    model, loader, device, steps=1, lr=1e-3
):
    model = configure_tent(model)
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
    )

    correct, total, total_loss = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        for _ in range(steps):
            tent_adapt(model, x, optimizer)

        with torch.no_grad():
            out = model(x)
            loss = criterion(out, y)

        total_loss += loss.item() * y.size(0)
        preds = out.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    acc = 100.0 * correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss

############################################
# Main
############################################

def main():
    args = options()
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    num_clients = 3
    rounds = args.rounds
    save_every = 5

    run = new_run("fedtta")
    print("Run directory:", run)

    client_loaders, client_sizes = get_cifar10_client_loaders(num_clients)
    fog_loader = get_fog_loader()

    global_model = build_model(device)
    global_model.load_state_dict(
        torch.load("cifar10_resnet18.pth", map_location=device)
    )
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

        fog_acc_before, fog_loss_before = eval_fog(
            global_model, fog_loader, device
        )

        fog_acc_after, fog_loss_after = eval_fog_with_tent(
            copy.deepcopy(global_model),
            fog_loader,
            device,
            steps=1,
            lr=1e-3,
        )

        ckpt = None
        if (r % save_every == 0) or (r == rounds):
            ckpt = f"{run}/round_{r:03d}.pth"
            atomic_torch_save(global_state, ckpt)

        log = {
            "round": r,
            "local_epochs": args.local_epochs,
            "lr": args.lr,
            "seed": SEED,
            "fog_acc_before": fog_acc_before,
            "fog_loss_before": fog_loss_before,
            "fog_acc_after": fog_acc_after,
            "fog_loss_after": fog_loss_after,
            "client_loss": client_losses,
            "checkpoint": ckpt,
        }

        print(
            f"[Round {r:03d}] "
            f"before={fog_acc_before:.2f}% | "
            f"after={fog_acc_after:.2f}%"
        )

        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

    print("FedTTA complete. Metrics:", metrics_path)


if __name__ == "__main__":
    main()
