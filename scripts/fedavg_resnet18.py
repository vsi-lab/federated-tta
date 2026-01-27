import os
import json
import copy
import random
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm import tqdm


# -----------------------------
# Utils
# -----------------------------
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


# -----------------------------
# Models
# -----------------------------
def build_model(device):
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(device)


# -----------------------------
# Data
# -----------------------------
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
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    data = torch.stack([transform(img) for img in data])
    labels = torch.tensor(labels)

    dataset = TensorDataset(data, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


# -----------------------------
# Training / Eval
# -----------------------------
def train_one_epoch(model, loader, device):
    model.train()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4
    )
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * y.size(0)

    return total_loss / len(loader.dataset)


def eval_fog(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            total_loss += loss.item() * y.size(0)
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    acc = 100.0 * correct / total
    return acc, total_loss / total


def fedavg(global_state, client_states, client_sizes):
    new_state = {}
    total = sum(client_sizes)

    for k in global_state.keys():
        new_state[k] = sum(
            client_states[i][k] * (client_sizes[i] / total)
            for i in range(len(client_states))
        )

    return new_state


# -----------------------------
# Main
# -----------------------------
def main():
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    num_clients = 3
    rounds = 50
    save_every = 5

    os.makedirs("checkpoints_fedavg", exist_ok=True)

    client_loaders, client_sizes = get_cifar10_client_loaders(num_clients)
    fog_loader = get_fog_loader()

    global_model = build_model(device)
    global_model.load_state_dict(
        torch.load("cifar10_resnet18.pth", map_location=device)
    )
    global_state = copy.deepcopy(global_model.state_dict())

    metrics_path = "checkpoints_fedavg/metrics.jsonl"
    if not os.path.exists(metrics_path):
        open(metrics_path, "w").close()

    for r in range(1, rounds + 1):
        client_states = []
        client_losses = []

        for c in range(num_clients):
            model = build_model(device)
            model.load_state_dict(global_state)

            loss = train_one_epoch(model, client_loaders[c], device)
            client_losses.append(loss)
            client_states.append(copy.deepcopy(model.state_dict()))

        global_state = fedavg(global_state, client_states, client_sizes)
        global_model.load_state_dict(global_state)

        fog_acc, fog_loss = eval_fog(global_model, fog_loader, device)

        ckpt = None
        if (r % save_every == 0) or (r == rounds):
            ckpt = f"checkpoints_fedavg/round_{r:03d}.pth"
            atomic_torch_save(global_state, ckpt)

        log = {
            "round": r,
            "fog_acc": fog_acc,
            "fog_loss": fog_loss,
            "client_loss": client_losses,
            "checkpoint": ckpt,
        }

        print(f"[Round {r:03d}] fog_acc={fog_acc:.2f}%")

        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

    print("FedAvg complete.")


if __name__ == "__main__":
    main()
