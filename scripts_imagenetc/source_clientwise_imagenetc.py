import argparse, json, os, random
import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from datasets.choose_data import choose_eval_loader
from noniid_utils import dirichlet_partition, volume_imbalance


SEED = 42

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def eval_on_indices(model, dataset, indices, device, batch_size=100):
    model.eval()
    crit = nn.CrossEntropyLoss()

    subset = torch.utils.data.Subset(dataset, indices)
    loader = torch.utils.data.DataLoader(
        subset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    correct = total = 0
    total_loss = 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)
        loss = crit(out, y)
        bs = y.size(0)
        total_loss += loss.item() * bs
        total += bs
        correct += (out.argmax(1) == y).sum().item()

    acc = 100.0 * correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss, total

def make_client_indices(labels, num_clients, noniid_mode="iid",
                        alpha=0.5, min_size=100, max_size=2000):
    labels = np.asarray(labels)

    if noniid_mode == "iid":
        all_idx = np.random.permutation(len(labels))
        return [x.tolist() for x in np.array_split(all_idx, num_clients)]

    if noniid_mode == "dirichlet":
        return dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)

    if noniid_mode == "volume":
        all_idx = np.random.permutation(len(labels))
        base = [x.tolist() for x in np.array_split(all_idx, num_clients)]
        return volume_imbalance(base, min_size=min_size, max_size=max_size)

    if noniid_mode == "integrated":
        client_indices = dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)
        return volume_imbalance(client_indices, min_size=min_size, max_size=max_size)

    raise ValueError(f"Unknown noniid_mode: {noniid_mode}")

def load_model(name, device):
    if name == "resnet18":
        w = models.ResNet18_Weights.IMAGENET1K_V1
        m = models.resnet18(weights=w).to(device)
        return m
    if name == "resnet50":
        w = models.ResNet50_Weights.IMAGENET1K_V2
        m = models.resnet50(weights=w).to(device)
        return m
    raise ValueError("model must be resnet18 or resnet50")

def main():
    set_seed()

    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", default="fog")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--model", choices=["resnet18", "resnet50"], default="resnet50")
    ap.add_argument("--batch_size", type=int, default=100)

    ap.add_argument("--num_clients", type=int, default=5)
    ap.add_argument("--noniid_mode", choices=["iid", "dirichlet", "volume", "integrated"], default="dirichlet")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--min_size", type=int, default=100)
    ap.add_argument("--max_size", type=int, default=2000)

    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load ImageNet-C eval dataset (ImageFolder) via your unified loader
    loader, meta = choose_eval_loader("imagenetc", args.corruption, args.severity, batch_size=args.batch_size)
    dataset = loader.dataset  # ImageFolder
    labels = np.array(dataset.targets)

    print("Eval meta:", meta)
    print(f"Model: {args.model} | noniid: {args.noniid_mode}")

    client_indices = make_client_indices(
        labels=labels,
        num_clients=args.num_clients,
        noniid_mode=args.noniid_mode,
        alpha=args.alpha,
        min_size=args.min_size,
        max_size=args.max_size
    )

    model = load_model(args.model, device)

    per_client = []
    w_correct_before = 0
    w_total = 0

    # "before" here is just source-only accuracy (no adaptation)
    for cid, idxs in enumerate(client_indices):
        acc, loss, n = eval_on_indices(model, dataset, idxs, device, batch_size=args.batch_size)
        print(f"[Client {cid}] n={n} acc={acc:.2f}% loss={loss:.4f}")
        per_client.append({"client": cid, "n": n, "acc": acc, "loss": loss})
        w_correct_before += (acc/100.0) * n
        w_total += n

    weighted_acc = 100.0 * w_correct_before / max(w_total, 1)
    print(f"[SOURCE-clientwise {args.model} {args.noniid_mode}] weighted_acc={weighted_acc:.2f}% total={w_total}")

    out = {
        "dataset": "imagenetc",
        "corruption": args.corruption,
        "severity": args.severity,
        "model": args.model,
        "noniid_mode": args.noniid_mode,
        "alpha": args.alpha if args.noniid_mode in ["dirichlet", "integrated"] else None,
        "min_size": args.min_size if args.noniid_mode in ["volume", "integrated"] else None,
        "max_size": args.max_size if args.noniid_mode in ["volume", "integrated"] else None,
        "weighted_acc": weighted_acc,
        "per_client": per_client,
        "meta": meta,
    }

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
        print("Saved:", args.out_json)

if __name__ == "__main__":
    main()
