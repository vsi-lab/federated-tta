if __package__:
    from .protocol import new_run, options
else:
    from protocol import new_run, options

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

SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def atomic_torch_save(state, path):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)

def build_model(device):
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
    dataset = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
    indices = np.random.permutation(len(dataset))
    splits = np.array_split(indices, num_clients)

    loaders, sizes = [], []
    for s in splits:
        subset = Subset(dataset, s.tolist())
        loader = DataLoader(subset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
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
    x = torch.stack([transform(img) for img in data])
    y = torch.tensor(labels, dtype=torch.long)
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

def train_one_epoch(model, loader, device, lr=0.01):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, total = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        opt.step()
        total_loss += loss.item() * y.size(0)
        total += y.size(0)
    return total_loss / max(total, 1)

@torch.no_grad()
def eval_fog(model, loader, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    correct, total, total_loss = 0, 0, 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)
        loss = loss_fn(out, y)
        total_loss += loss.item() * y.size(0)
        pred = out.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total, total_loss / total

def batchnorm_keys(model):
    # Shortcut BNs have numeric names such as layer2.0.downsample.1.
    return {
        f"{name}.{key}" if name else key
        for name, module in model.named_modules()
        if isinstance(module, nn.BatchNorm2d)
        for key in module.state_dict()
    }


def fedavg_excluding_bn(global_state, client_states, client_sizes, bn_keys):
    new_state = copy.deepcopy(global_state)
    total = float(sum(client_sizes))

    for k in new_state.keys():
        if k in bn_keys:
            # keep global BN as-is (but we won't use it; clients keep their own BN anyway)
            continue
        new_state[k] = sum(client_states[i][k] * (client_sizes[i] / total) for i in range(len(client_states)))
    return new_state

def main():
    args = options()
    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    num_clients = 3
    rounds = args.rounds
    save_every = 5

    run = new_run("fedbn")
    print("Run directory:", run)

    client_loaders, client_sizes = get_cifar10_client_loaders(num_clients=num_clients)
    fog_loader = get_fog_loader()

    # Initialize server weights from pretrained CIFAR-10 checkpoint
    server_model = build_model(device)
    server_model.load_state_dict(torch.load("cifar10_resnet18.pth", map_location=device))
    bn_keys = batchnorm_keys(server_model)
    server_state = copy.deepcopy(server_model.state_dict())

    # Each client keeps its own BN state across rounds
    client_states = [copy.deepcopy(server_state) for _ in range(num_clients)]

    metrics_path = os.path.join(run, "metrics.jsonl")

    for r in range(1, rounds + 1):
        # Evaluation consumes different amounts of RNG across methods.
        set_seed(SEED + r)
        trained_client_states = []
        client_losses = []

        for c in range(num_clients):
            model = build_model(device)
            model.load_state_dict(client_states[c])  # load client's own state (includes BN)

            losses = [
                train_one_epoch(model, client_loaders[c], device, lr=args.lr)
                for _ in range(args.local_epochs)
            ]
            loss = sum(losses) / len(losses)
            client_losses.append(loss)

            trained_client_states.append(copy.deepcopy(model.state_dict()))

        # Aggregate NON-BN params into server_state
        server_state = fedavg_excluding_bn(server_state, trained_client_states, client_sizes, bn_keys)

        # Push server NON-BN params back to each client, but keep client BN
        for c in range(num_clients):
            updated = copy.deepcopy(trained_client_states[c])
            for k in updated.keys():
                if k not in bn_keys:
                    updated[k] = server_state[k]
            client_states[c] = updated

        # Evaluate: use the "average" of client performance on fog (each with its own BN)
        fog_accs, fog_losses = [], []
        for c in range(num_clients):
            m = build_model(device)
            m.load_state_dict(client_states[c])
            acc, loss = eval_fog(m, fog_loader, device)
            fog_accs.append(acc)
            fog_losses.append(loss)

        avg_acc = float(np.mean(fog_accs))
        avg_loss = float(np.mean(fog_losses))

        ckpt = None
        if (r % save_every == 0) or (r == rounds):
            ckpt = f"{run}/round_{r:03d}.pth"
            atomic_torch_save({"server_state": server_state, "client_states": client_states}, ckpt)

        log = {
            "round": r,
            "local_epochs": args.local_epochs,
            "lr": args.lr,
            "seed": SEED,
            "fog_acc_mean": avg_acc,
            "fog_loss_mean": avg_loss,
            "fog_acc_clients": fog_accs,
            "client_loss": client_losses,
            "checkpoint": ckpt,
        }
        print(f"[Round {r:03d}] fog_acc_mean={avg_acc:.2f}% (clients: {', '.join(f'{a:.2f}' for a in fog_accs)})")

        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

    print("FedBN complete. Metrics:", metrics_path)

if __name__ == "__main__":
    main()
