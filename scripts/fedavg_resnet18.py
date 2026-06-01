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
import argparse

# Non-IID helpers (expects /workspace/FedTTA-experiments/noniid_utils.py)
from noniid_utils import dirichlet_partition, volume_imbalance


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


def get_cifar10_train_dataset(root="./data"):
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
    return dataset


def make_client_loaders_from_indices(dataset, client_indices, batch_size=128):
    client_loaders = []
    client_sizes = []
    for idx in client_indices:
        subset = Subset(dataset, idx)
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        client_loaders.append(loader)
        client_sizes.append(len(subset))
    return client_loaders, client_sizes


def sample_client_indices(dataset, num_clients, noniid_mode="iid", alpha=0.5,
                          min_size=100, max_size=2000):
    """
    Returns list of indices per client.
    noniid_mode:
      - iid: random equal split (baseline)
      - dirichlet: class imbalance only
      - volume: data volume imbalance only (random sizes)
      - integrated: dirichlet + volume
    """
    n = len(dataset)
    labels = np.array(dataset.targets)

    if noniid_mode == "iid":
        indices = np.random.permutation(n)
        splits = np.array_split(indices, num_clients)
        return [s.tolist() for s in splits]

    if noniid_mode == "dirichlet":
        client_indices = dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)
        return client_indices

    if noniid_mode == "volume":
        # start from iid split, then subsample sizes
        indices = np.random.permutation(n)
        splits = np.array_split(indices, num_clients)
        base = [s.tolist() for s in splits]
        return volume_imbalance(base, min_size=min_size, max_size=max_size)

    if noniid_mode == "integrated":
        client_indices = dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)
        client_indices = volume_imbalance(client_indices, min_size=min_size, max_size=max_size)
        return client_indices

    raise ValueError(f"Unknown noniid_mode: {noniid_mode}")


def get_fog_loader(batch_size=100):
    """
    CIFAR-10-C fog corruption loader.
    Expects:
      CIFAR-10-C/fog.npy
      CIFAR-10-C/labels.npy
    """
    data = np.load("CIFAR-10-C/fog.npy")       # (10000, 32, 32, 3)
    labels = np.load("CIFAR-10-C/labels.npy")  # (10000,)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    x = torch.stack([transform(img) for img in data])
    y = torch.tensor(labels, dtype=torch.long)

    ds = TensorDataset(x, y)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return loader


# -----------------------------
# Train / Eval
# -----------------------------
def train_one_epoch(model, loader, device, lr=1e-3):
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
# FedAvg aggregation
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_clients", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--local_epochs", type=int, default=20)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)

    # non-IID knobs
    parser.add_argument("--noniid_mode", type=str, default="iid",
                        choices=["iid", "dirichlet", "volume", "integrated"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--min_size", type=int, default=100)
    parser.add_argument("--max_size", type=int, default=2000)

    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    exp_name = f"fedavg_le{args.local_epochs}_{args.noniid_mode}"
    if args.noniid_mode in ["dirichlet", "integrated"]:
        exp_name += f"_a{args.alpha}"
    if args.noniid_mode in ["volume", "integrated"]:
        exp_name += f"_v{args.min_size}-{args.max_size}"

    out_dir = f"exp_checkpoints/checkpoints_{exp_name}"
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    if not os.path.exists(metrics_path):
        open(metrics_path, "w").close()

    # dataset & eval loader
    train_dataset = get_cifar10_train_dataset(root="./data")
    fog_loader = get_fog_loader()

    # init global model from pretrained
    global_model = build_model(device)
    global_model.load_state_dict(torch.load("cifar10_resnet18.pth", map_location=device))
    global_state = copy.deepcopy(global_model.state_dict())

    for r in range(1, args.rounds + 1):
        # ---- resample non-IID split EVERY round (Hunmin requirement) ----
        client_indices = sample_client_indices(
            dataset=train_dataset,
            num_clients=args.num_clients,
            noniid_mode=args.noniid_mode,
            alpha=args.alpha,
            min_size=args.min_size,
            max_size=args.max_size
        )
        client_loaders, client_sizes = make_client_loaders_from_indices(
            train_dataset, client_indices, batch_size=128
        )

        client_states = []
        client_losses = []

        for c in range(args.num_clients):
            model = build_model(device)
            model.load_state_dict(global_state)

            loss = 0.0
            for _ in range(args.local_epochs):
                loss = train_one_epoch(model, client_loaders[c], device, lr=args.lr)

            client_losses.append(loss)
            client_states.append(copy.deepcopy(model.state_dict()))

        global_state = fedavg(global_state, client_states, client_sizes)
        global_model.load_state_dict(global_state)

        fog_acc, fog_loss = eval_fog(global_model, fog_loader, device)

        ckpt = None
        if (r % args.save_every == 0) or (r == args.rounds):
            ckpt = os.path.join(out_dir, f"round_{r:03d}.pth")
            atomic_torch_save(global_state, ckpt)

        log = {
            "round": r,
            "fog_acc": fog_acc,
            "fog_loss": fog_loss,
            "client_loss": client_losses,
            "client_sizes": client_sizes,
            "checkpoint": ckpt,
            "noniid_mode": args.noniid_mode,
            "alpha": args.alpha,
            "min_size": args.min_size,
            "max_size": args.max_size,
            "local_epochs": args.local_epochs,
            "num_clients": args.num_clients,
        }

        print(f"[FedAvg {args.noniid_mode} Round {r:03d}] fog_acc={fog_acc:.2f}%")

        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

    print("FedAvg complete. Metrics:", metrics_path)


if __name__ == "__main__":
    main()
