import argparse, copy, json, os, random, sys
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

@torch.no_grad()
def eval_acc(model, loader, device):
    model.eval()
    correct = total = 0
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    for x,y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)
        loss = criterion(out, y)
        total_loss += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    acc = 100.0 * correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss

def entropy_loss(logits):
    p = torch.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-12)).sum(dim=1).mean()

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

def fedavg(global_state, client_states, client_sizes):
    new_state = copy.deepcopy(global_state)
    total = float(sum(client_sizes))
    for key in new_state.keys():
        new_state[key] = sum(
            (client_states[i][key].float() * (client_sizes[i] / total))
            for i in range(len(client_states))
        ).type_as(new_state[key])
    return new_state

def main():
    set_seed()

    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", default="fog")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--num_clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--local_steps", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--save_dir", default="exp_checkpoints/checkpoints_fedtta_imagenetc")

    ap.add_argument("--noniid_mode", type=str, default="iid",
                    choices=["iid", "dirichlet", "volume", "integrated"])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--min_size", type=int, default=100)
    ap.add_argument("--max_size", type=int, default=2000)

    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_loader, meta = choose_eval_loader("imagenetc", args.corruption, args.severity, batch_size=args.batch_size)
    print("Eval meta:", meta)

    dataset = full_loader.dataset
    labels = dataset.targets
    n = len(dataset)

    os.makedirs(args.save_dir, exist_ok=True)
    tag = f"{args.corruption}_s{args.severity}_{args.noniid_mode}"
    if args.noniid_mode in ["dirichlet", "integrated"]:
        tag += f"_a{args.alpha}"
    if args.noniid_mode in ["volume", "integrated"]:
        tag += f"_v{args.min_size}-{args.max_size}"
    metrics_path = os.path.join(args.save_dir, f"metrics_{tag}.jsonl")
    if not os.path.exists(metrics_path):
        open(metrics_path, "w").close()

    global_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(device)
    global_state = copy.deepcopy(global_model.state_dict())

    for r in range(1, args.rounds + 1):
        # resample partition EVERY round
        client_indices = sample_client_indices(
            labels=labels,
            num_clients=args.num_clients,
            noniid_mode=args.noniid_mode,
            alpha=args.alpha,
            min_size=args.min_size,
            max_size=args.max_size
        )
        client_sizes = [len(ci) for ci in client_indices]

        global_model.load_state_dict(global_state)
        acc_before, loss_before = eval_acc(global_model, full_loader, device)

        client_states = []
        for c in range(args.num_clients):
            model = models.resnet18(weights=None).to(device)
            model.load_state_dict(global_state)
            model.train()

            opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

            subset = Subset(dataset, client_indices[c])
            loader = DataLoader(subset, batch_size=args.batch_size, shuffle=True,
                                num_workers=2, pin_memory=True)

            step = 0
            for x,_ in loader:
                x = x.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = entropy_loss(logits)
                loss.backward()
                opt.step()
                step += 1
                if step >= args.local_steps:
                    break

            client_states.append(copy.deepcopy(model.state_dict()))

        global_state = fedavg(global_state, client_states, client_sizes)
        global_model.load_state_dict(global_state)
        acc_after, loss_after = eval_acc(global_model, full_loader, device)

        log = {
            "round": r,
            "corruption": args.corruption,
            "severity": args.severity,
            "num_clients": args.num_clients,
            "noniid_mode": args.noniid_mode,
            "alpha": args.alpha,
            "min_size": args.min_size,
            "max_size": args.max_size,
            "acc_before": acc_before,
            "loss_before": loss_before,
            "acc_after": acc_after,
            "loss_after": loss_after,
            "local_steps": args.local_steps,
            "lr": args.lr,
            "client_sizes": client_sizes,
        }
        print(f"[FedTTA {args.noniid_mode} Round {r:03d}] before={acc_before:.2f}% after={acc_after:.2f}%")
        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

    print("Done. Metrics:", metrics_path)

if __name__ == "__main__":
    main()
