import os
import json
import copy
import torch
import random
import numpy as np
from torch import nn, optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset

# --------------------
# Utils
# --------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# --------------------
# Data
# --------------------
def get_cifar10_client_loaders(num_clients, batch_size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
    indices = np.array_split(np.arange(len(dataset)), num_clients)

    loaders = []
    sizes = []

    for idx in indices:
        subset = Subset(dataset, idx)
        loaders.append(DataLoader(subset, batch_size=batch_size, shuffle=True))
        sizes.append(len(idx))

    return loaders, sizes

def get_fog_loader(batch_size=256):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    fog = np.load("CIFAR-10-C/fog.npy")
    labels = np.load("CIFAR-10-C/labels.npy")

    fog = fog[40000:50000]
    labels = labels[40000:50000]

    class FogDataset(torch.utils.data.Dataset):
        def __len__(self):
            return len(fog)
        def __getitem__(self, idx):
            return transform(fog[idx]), labels[idx]

    return DataLoader(FogDataset(), batch_size=batch_size, shuffle=False)

# --------------------
# Model
# --------------------
def build_model(device):
    model = models.resnet18(num_classes=10)

    # adding CIFAR-10 modification
    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = nn.Identity()

    return model.to(device)

# --------------------
# FedAvg aggregation
# --------------------
def fedavg(global_state, client_states, client_sizes):
    total = sum(client_sizes)
    new_state = {}

    for k in global_state.keys():
        new_state[k] = sum(
            client_states[i][k].float() * (client_sizes[i] / total)
            for i in range(len(client_states))
        ).type_as(global_state[k])

    return new_state

# --------------------
# Training (FedProx)
# --------------------
def train_one_epoch(model, loader, device, global_model, mu):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    total_loss = 0.0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        out = model(x)
        ce_loss = criterion(out, y)

        prox_loss = 0.0
        for p, gp in zip(model.parameters(), global_model.parameters()):
            prox_loss += torch.norm(p - gp) ** 2

        loss = ce_loss + (mu / 2) * prox_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

# --------------------
# Evaluation
# --------------------
def eval_fog(model, loader, device):
    model.eval()
    correct, total = 0, 0
    loss_fn = nn.CrossEntropyLoss()
    loss_sum = 0.0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss_sum += loss_fn(out, y).item()
            pred = out.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    return 100 * correct / total, loss_sum / len(loader)

# --------------------
# Main
# --------------------
def main():
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    num_clients = 3
    rounds = 50
    local_epochs = 20
    mu = 0.01
    save_every = 5

    os.makedirs("checkpoints_fedprox", exist_ok=True)

    client_loaders, client_sizes = get_cifar10_client_loaders(num_clients)
    fog_loader = get_fog_loader()

    global_model = build_model(device)
    global_model.load_state_dict(torch.load("cifar10_resnet18.pth", map_location=device))
    global_state = copy.deepcopy(global_model.state_dict())

    metrics_path = "checkpoints_fedprox/metrics.jsonl"
    open(metrics_path, "w").close()

    for r in range(1, rounds + 1):
        client_states = []
        client_losses = []

        for c in range(num_clients):
            model = build_model(device)
            model.load_state_dict(global_state)

            loss = 0.0
            for _ in range(local_epochs):
                loss = train_one_epoch(model, client_loaders[c], device, global_model, mu)

            client_losses.append(loss)
            client_states.append(copy.deepcopy(model.state_dict()))

        global_state = fedavg(global_state, client_states, client_sizes)
        global_model.load_state_dict(global_state)

        fog_acc, fog_loss = eval_fog(global_model, fog_loader, device)

        ckpt = None
        if r % save_every == 0 or r == rounds:
            ckpt = f"checkpoints_fedprox/round_{r:03d}.pth"
            torch.save(global_state, ckpt)

        log = {
            "round": r,
            "fog_acc": fog_acc,
            "fog_loss": fog_loss,
            "client_loss": client_losses,
            "checkpoint": ckpt
        }

        print(f"[FedProx μ={mu} Round {r:03d}] fog_acc={fog_acc:.2f}%")

        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

    print("FedProx complete. Metrics:", metrics_path)

if __name__ == "__main__":
    main()
