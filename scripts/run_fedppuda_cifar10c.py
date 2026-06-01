import os
import sys
import json
import copy
import random
import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader, Subset, TensorDataset

from noniid_utils import dirichlet_partition, volume_imbalance
from fedppuda_utils import local_fedppuda_train, bn_affine_fedavg


SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(device):
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(device)


def get_fog_dataset():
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


def get_fog_eval_loader(batch_size=100):
    ds, _ = get_fog_dataset()
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )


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
        total += bs
        total_loss += loss.item() * bs
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()

    acc = 100.0 * correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss


def append_jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--eval_batch_size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--confidence_thresh", type=float, default=0.9)
    parser.add_argument("--entropy_weight", type=float, default=0.01)
    parser.add_argument("--save_every", type=int, default=5)

    parser.add_argument("--noniid_mode", type=str, default="iid",
                        choices=["iid", "dirichlet", "volume", "integrated"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--min_size", type=int, default=100)
    parser.add_argument("--max_size", type=int, default=2000)

    parser.add_argument("--save_dir", type=str, required=True)

    args = parser.parse_args()
    set_seed()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    os.makedirs(args.save_dir, exist_ok=True)
    metrics_path = os.path.join(args.save_dir, "metrics.jsonl")

    fog_dataset, fog_labels = get_fog_dataset()
    fog_eval_loader = get_fog_eval_loader(batch_size=args.eval_batch_size)

    global_model = build_model(device)
    global_model.load_state_dict(torch.load("cifar10_resnet18.pth", map_location=device))
    global_state = copy.deepcopy(global_model.state_dict())

    for r in range(1, args.rounds + 1):
        global_model.load_state_dict(global_state)
        before_acc, before_loss = eval_fog(global_model, fog_eval_loader, device)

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
        client_selected = []

        for c in range(args.num_clients):
            local_model = build_model(device)
            local_model.load_state_dict(global_state)

            local_model, stats = local_fedppuda_train(
                model=local_model,
                loader=client_loaders[c],
                device=device,
                local_epochs=args.local_epochs,
                lr=args.lr,
                confidence_thresh=args.confidence_thresh,
                entropy_weight=args.entropy_weight,
            )

            client_states.append(copy.deepcopy(local_model.state_dict()))
            client_losses.append(stats["avg_loss"])
            client_selected.append(stats["avg_pseudo_selected"])

        global_state = bn_affine_fedavg(global_state, client_states)
        global_model.load_state_dict(global_state)

        after_acc, after_loss = eval_fog(global_model, fog_eval_loader, device)

        row = {
            "round": r,
            "method": "fedppuda",
            "dataset": "cifar10c_fog",
            "noniid_mode": args.noniid_mode,
            "num_clients": args.num_clients,
            "local_epochs": args.local_epochs,
            "lr": args.lr,
            "confidence_thresh": args.confidence_thresh,
            "entropy_weight": args.entropy_weight,
            "before_acc": before_acc,
            "before_loss": before_loss,
            "after_acc": after_acc,
            "after_loss": after_loss,
            "avg_client_loss": float(np.mean(client_losses)),
            "avg_pseudo_selected": float(np.mean(client_selected)),
            "avg_client_size": float(np.mean(client_sizes)),
        }
        append_jsonl(metrics_path, row)

        if (r % args.save_every == 0) or (r == args.rounds):
            ckpt_path = os.path.join(args.save_dir, f"model_round_{r}.pth")
            torch.save(global_state, ckpt_path)

        print(
            f"[Round {r:03d}] "
            f"before_acc={before_acc:.2f} "
            f"after_acc={after_acc:.2f} "
            f"avg_pseudo_selected={np.mean(client_selected):.2f}"
        )


if __name__ == "__main__":
    main()
