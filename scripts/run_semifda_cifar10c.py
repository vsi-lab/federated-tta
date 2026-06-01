import os
import sys
import copy
import json
import random
import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader, Subset, TensorDataset

from noniid_utils import dirichlet_partition, volume_imbalance
from semifda_utils import (
    atomic_torch_save,
    append_jsonl,
    compute_server_covariance,
    covariance_alignment_loss,
    freeze_head_train_encoder,
    encoder_fedavg,
)

SEED = 42


# -----------------------------
# Utils
# -----------------------------
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# -----------------------------
# Model / Data
# -----------------------------
def build_model(device):
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(device)


def get_cifar10_train_dataset(root="./data"):
    """
    Augmented train set, kept here for consistency with existing repo style.
    Used only for loading pretrained source model compatibility if needed elsewhere.
    """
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


def get_cifar10_server_dataset(root="./data"):
    """
    Clean normalized server dataset for covariance computation.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])
    dataset = torchvision.datasets.CIFAR10(
        root=root, train=True, download=True, transform=transform
    )
    return dataset


def get_fog_dataset():
    """
    CIFAR-10-C fog corruption dataset.
    We use labels ONLY for partition simulation / evaluation, not for local SemiFDA training.
    """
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
    return ds, labels


def make_loaders_from_indices(dataset, client_indices, batch_size=128, shuffle=True):
    loaders = []
    sizes = []
    for idx in client_indices:
        subset = Subset(dataset, idx)
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=2,
            pin_memory=True,
        )
        loaders.append(loader)
        sizes.append(len(subset))
    return loaders, sizes


def sample_client_indices_from_labels(labels, num_clients, noniid_mode="iid",
                                      alpha=0.5, min_size=100, max_size=2000):
    n = len(labels)
    labels = np.array(labels)

    if noniid_mode == "iid":
        idx = np.random.permutation(n)
        splits = np.array_split(idx, num_clients)
        return [s.tolist() for s in splits]

    if noniid_mode == "dirichlet":
        return dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)

    if noniid_mode == "volume":
        idx = np.random.permutation(n)
        splits = np.array_split(idx, num_clients)
        base = [s.tolist() for s in splits]
        return volume_imbalance(base, min_size=min_size, max_size=max_size)

    if noniid_mode == "integrated":
        client_indices = dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)
        return volume_imbalance(client_indices, min_size=min_size, max_size=max_size)

    raise ValueError(f"Unknown noniid_mode: {noniid_mode}")


def get_eval_loader(dataset, batch_size=100):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )


# -----------------------------
# Train / Eval
# -----------------------------
def local_semifda_train(model, loader, server_cov, device, local_epochs=1, lr=1e-3):
    """
    SemiFDA local client update:
    - train encoder only
    - classifier head frozen
    - unlabeled target batches
    """
    freeze_head_train_encoder(model)
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4)

    total_loss = 0.0
    total_steps = 0

    for _ in range(local_epochs):
        for inputs, _targets in loader:
            if inputs.size(0) < 2:
                continue

            inputs = inputs.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = covariance_alignment_loss(model, inputs, server_cov)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_steps += 1

    return total_loss / max(total_steps, 1)


@torch.no_grad()
def eval_target(model, loader, device):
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
        total += bs
        total_loss += loss.item() * bs
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()

    acc = 100.0 * correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--eval_batch_size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--server_cov_samples", type=int, default=10000)
    parser.add_argument("--save_dir", type=str, default="")

    parser.add_argument("--noniid_mode", type=str, default="iid",
                        choices=["iid", "dirichlet", "volume", "integrated"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--min_size", type=int, default=100)
    parser.add_argument("--max_size", type=int, default=2000)

    args = parser.parse_args()

    set_seed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    exp_name = f"semifda_cifar10c_{args.noniid_mode}"
    if args.noniid_mode in ["dirichlet", "integrated"]:
        exp_name += f"_a{args.alpha}"
    if args.noniid_mode in ["volume", "integrated"]:
        exp_name += f"_v{args.min_size}-{args.max_size}"

    out_dir = args.save_dir if args.save_dir else f"exp_checkpoints/checkpoints_{exp_name}"
    os.makedirs(out_dir, exist_ok=True)

    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    if not os.path.exists(metrics_path):
        open(metrics_path, "w").close()

    # Server/source data for covariance
    server_dataset = get_cifar10_server_dataset(root="./data")
    server_loader = DataLoader(
        server_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # Target/fog data for local unlabeled updates + eval
    fog_dataset, fog_labels = get_fog_dataset()
    fog_eval_loader = get_eval_loader(fog_dataset, batch_size=args.eval_batch_size)

    # Init model from pretrained source model
    global_model = build_model(device)
    global_model.load_state_dict(torch.load("cifar10_resnet18.pth", map_location=device))
    global_state = copy.deepcopy(global_model.state_dict())

    # Compute server covariance ONCE, matching paper
    server_cov = compute_server_covariance(
        global_model,
        server_loader,
        device=device,
        max_samples=args.server_cov_samples,
    )
    print("Computed server covariance with shape:", tuple(server_cov.shape))

    for r in range(1, args.rounds + 1):
        # Evaluate before adaptation/aggregation this round
        global_model.load_state_dict(global_state)
        before_acc, before_loss = eval_target(global_model, fog_eval_loader, device)

        # Re-sample target partitions every round
        client_indices = sample_client_indices_from_labels(
            labels=fog_labels,
            num_clients=args.num_clients,
            noniid_mode=args.noniid_mode,
            alpha=args.alpha,
            min_size=args.min_size,
            max_size=args.max_size,
        )
        client_loaders, client_sizes = make_loaders_from_indices(
            fog_dataset,
            client_indices,
            batch_size=args.batch_size,
            shuffle=True,
        )

        client_states = []
        client_losses = []

        for c in range(args.num_clients):
            model = build_model(device)
            model.load_state_dict(global_state)

            loss = local_semifda_train(
                model=model,
                loader=client_loaders[c],
                server_cov=server_cov,
                device=device,
                local_epochs=args.local_epochs,
                lr=args.lr,
            )

            client_states.append(copy.deepcopy(model.state_dict()))
            client_losses.append(loss)

        # Aggregate encoder only
        global_state = encoder_fedavg(global_state, client_states, client_sizes)
        global_model.load_state_dict(global_state)

        after_acc, after_loss = eval_target(global_model, fog_eval_loader, device)

        row = {
            "round": r,
            "method": "semifda",
            "dataset": "cifar10c_fog",
            "noniid_mode": args.noniid_mode,
            "num_clients": args.num_clients,
            "local_epochs": args.local_epochs,
            "lr": args.lr,
            "before_acc": before_acc,
            "before_loss": before_loss,
            "after_acc": after_acc,
            "after_loss": after_loss,
            "avg_client_loss": float(np.mean(client_losses)),
            "avg_client_size": float(np.mean(client_sizes)),
        }
        append_jsonl(metrics_path, row)

        print(
            f"[Round {r:03d}] "
            f"before_acc={before_acc:.2f} "
            f"after_acc={after_acc:.2f} "
            f"avg_client_loss={np.mean(client_losses):.4f}"
        )

        # Save latest every round
        atomic_torch_save(global_state, os.path.join(out_dir, "latest.pth"))

        # Periodic checkpoint
        if (r % args.save_every == 0) or (r == args.rounds):
            atomic_torch_save(global_state, os.path.join(out_dir, f"round_{r:03d}.pth"))

    print(f"Done. Metrics written to: {metrics_path}")


if __name__ == "__main__":
    main()
