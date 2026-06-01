import argparse, json, os, random, sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import models

# allow importing from repo root when running as script
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from noniid_utils import dirichlet_partition, volume_imbalance
from datasets.choose_data import choose_eval_loader

SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def entropy_loss(logits):
    p = torch.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-12)).sum(dim=1).mean()

@torch.no_grad()
def eval_acc(model, loader, device):
    model.eval()
    correct = total = 0
    for x,y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(total, 1)

def iid_partition_indices(n, k):
    idx = np.random.permutation(n)
    splits = np.array_split(idx, k)
    return [s.tolist() for s in splits]

def sample_client_indices(labels, num_clients, noniid_mode="iid", alpha=0.5, min_size=100, max_size=2000):
    labels = np.asarray(labels)

    if noniid_mode == "iid":
        return iid_partition_indices(len(labels), num_clients)

    if noniid_mode == "dirichlet":
        return dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)

    if noniid_mode == "volume":
        base = iid_partition_indices(len(labels), num_clients)
        return volume_imbalance(base, min_size=min_size, max_size=max_size)

    if noniid_mode == "integrated":
        client_indices = dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)
        return volume_imbalance(client_indices, min_size=min_size, max_size=max_size)

    raise ValueError(f"Unknown noniid_mode: {noniid_mode}")

def main():
    set_seed(SEED)

    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", default="fog")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--num_clients", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)

    ap.add_argument("--noniid_mode", type=str, default="iid",
                    choices=["iid", "dirichlet", "volume", "integrated"])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--min_size", type=int, default=100)
    ap.add_argument("--max_size", type=int, default=2000)

    ap.add_argument("--out_dir", default="exp_checkpoints/checkpoints_tent_imagenetc")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_loader, meta = choose_eval_loader("imagenetc", args.corruption, args.severity, batch_size=args.batch_size)
    print("Eval meta:", meta)
    dataset = full_loader.dataset
    labels = dataset.targets

    # One-time partition (TENT is local-only baseline; no rounds, no aggregation)
    client_indices = sample_client_indices(
        labels=labels,
        num_clients=args.num_clients,
        noniid_mode=args.noniid_mode,
        alpha=args.alpha,
        min_size=args.min_size,
        max_size=args.max_size
    )
    client_sizes = [len(ci) for ci in client_indices]
    total_n = float(sum(client_sizes))

    os.makedirs(args.out_dir, exist_ok=True)
    tag = f"{args.corruption}_s{args.severity}_{args.noniid_mode}"
    if args.noniid_mode in ["dirichlet", "integrated"]:
        tag += f"_a{args.alpha}"
    if args.noniid_mode in ["volume", "integrated"]:
        tag += f"_v{args.min_size}-{args.max_size}"
    metrics_path = os.path.join(args.out_dir, f"metrics_{tag}.json")

    per_client = []
    w_before = 0.0
    w_after = 0.0

    for c in range(args.num_clients):
        subset = Subset(dataset, client_indices[c])
        loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)

        # each client starts from same pretrained model
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(device)

        acc_before = eval_acc(model, loader, device)

        model.train()
        opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

        step = 0
        for x,_ in loader:
            x = x.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = entropy_loss(logits)
            loss.backward()
            opt.step()
            step += 1
            if step >= args.steps:
                break

        acc_after = eval_acc(model, loader, device)

        w = client_sizes[c] / total_n
        w_before += w * acc_before
        w_after += w * acc_after

        per_client.append({
            "client": c,
            "n": client_sizes[c],
            "acc_before": acc_before,
            "acc_after": acc_after
        })

        print(f"[Client {c}] n={client_sizes[c]} before={acc_before:.2f}% after={acc_after:.2f}%")

    summary = {
        "dataset": "imagenetc",
        "corruption": args.corruption,
        "severity": args.severity,
        "num_clients": args.num_clients,
        "noniid_mode": args.noniid_mode,
        "alpha": args.alpha,
        "min_size": args.min_size,
        "max_size": args.max_size,
        "steps": args.steps,
        "lr": args.lr,
        "client_sizes": client_sizes,
        "weighted_before": w_before,
        "weighted_after": w_after,
        "per_client": per_client
    }

    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[TENT-clientwise {args.noniid_mode}] weighted_before={w_before:.2f}% weighted_after={w_after:.2f}%")
    print("Saved:", metrics_path)

if __name__ == "__main__":
    main()
