import argparse, copy, json, os, random, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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

@torch.no_grad()
def eval_acc(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(total, 1)

def freeze_all_but_bn_affine(model):
    for p in model.parameters():
        p.requires_grad = False

    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            if m.weight is not None:
                m.weight.requires_grad = True
            if m.bias is not None:
                m.bias.requires_grad = True

def pseudo_label_loss(logits, confidence_thresh=0.9):
    probs = torch.softmax(logits, dim=1)
    conf, pseudo = probs.max(dim=1)
    mask = conf.ge(confidence_thresh)

    if mask.sum().item() == 0:
        return None, 0

    loss = F.cross_entropy(logits[mask], pseudo[mask])
    return loss, int(mask.sum().item())

def entropy_loss(logits):
    p = torch.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-12)).sum(dim=1).mean()

def local_fedppuda_train(
    model,
    loader,
    device,
    local_steps=1,
    lr=1e-4,
    confidence_thresh=0.9,
    entropy_weight=0.01,
):
    model = copy.deepcopy(model)
    freeze_all_but_bn_affine(model)
    model.eval()  # keep BN running stats frozen

    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        return model, {"avg_loss": 0.0, "avg_pseudo_selected": 0.0}

    opt = optim.SGD(params, lr=lr, momentum=0.9)

    total_loss = 0.0
    total_steps = 0
    total_selected = 0

    for x, _ in loader:
        x = x.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        logits = model(x)

        pl_loss, nsel = pseudo_label_loss(logits, confidence_thresh=confidence_thresh)
        ent = entropy_loss(logits)

        if pl_loss is None:
            loss = entropy_weight * ent
        else:
            loss = pl_loss + entropy_weight * ent

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()

        total_loss += loss.item()
        total_steps += 1
        total_selected += nsel

        if total_steps >= local_steps:
            break

    return model, {
        "avg_loss": total_loss / max(total_steps, 1),
        "avg_pseudo_selected": total_selected / max(total_steps, 1),
    }

def bn_affine_fedavg(global_state, client_states, client_sizes):
    new_state = copy.deepcopy(global_state)
    total = float(sum(client_sizes))

    for k in new_state.keys():
        if not (k.endswith(".weight") or k.endswith(".bias")):
            continue
        if (".bn" not in k) and (not k.startswith("bn")):
            continue

        new_state[k] = sum(
            (client_states[i][k].float() * (client_sizes[i] / total))
            for i in range(len(client_states))
        ).type_as(new_state[k])

    return new_state

def main():
    set_seed()

    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", default="fog")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--num_clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--local_steps", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--confidence_thresh", type=float, default=0.9)
    ap.add_argument("--entropy_weight", type=float, default=0.01)
    ap.add_argument("--save_dir", default="exp_checkpoints/checkpoints_fedppuda_imagenetc")
    ap.add_argument("--save_every", type=int, default=5)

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

    os.makedirs(args.save_dir, exist_ok=True)
    tag = f"{args.corruption}_s{args.severity}_{args.noniid_mode}"
    if args.noniid_mode in ["dirichlet", "integrated"]:
        tag += f"_a{args.alpha}"
    if args.noniid_mode in ["volume", "integrated"]:
        tag += f"_v{args.min_size}-{args.max_size}"
    metrics_path = os.path.join(args.save_dir, f"metrics_{tag}.jsonl")

    global_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(device)
    global_state = copy.deepcopy(global_model.state_dict())

    for r in range(1, args.rounds + 1):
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
        acc_before = eval_acc(global_model, full_loader, device)

        client_states = []
        client_losses = []
        client_selected = []

        for c in range(args.num_clients):
            local_model = models.resnet18(weights=None).to(device)
            local_model.load_state_dict(global_state)

            subset = Subset(dataset, client_indices[c])
            loader = DataLoader(
                subset,
                batch_size=args.batch_size,
                shuffle=True,
                num_workers=2,
                pin_memory=True,
            )

            local_model, stats = local_fedppuda_train(
                local_model,
                loader,
                device,
                local_steps=args.local_steps,
                lr=args.lr,
                confidence_thresh=args.confidence_thresh,
                entropy_weight=args.entropy_weight,
            )

            client_states.append(copy.deepcopy(local_model.state_dict()))
            client_losses.append(stats["avg_loss"])
            client_selected.append(stats["avg_pseudo_selected"])

        global_state = bn_affine_fedavg(global_state, client_states, client_sizes)
        global_model.load_state_dict(global_state)
        acc_after = eval_acc(global_model, full_loader, device)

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
            "acc_after": acc_after,
            "local_steps": args.local_steps,
            "lr": args.lr,
            "confidence_thresh": args.confidence_thresh,
            "entropy_weight": args.entropy_weight,
            "avg_client_loss": float(np.mean(client_losses)),
            "avg_pseudo_selected": float(np.mean(client_selected)),
            "client_sizes": client_sizes,
        }
        print(f"[FedPP-UDA-ImageNetC {args.noniid_mode} Round {r:03d}] before={acc_before:.2f}% after={acc_after:.2f}% avg_pseudo_selected={np.mean(client_selected):.2f}")
        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

        if (r % args.save_every == 0) or (r == args.rounds):
            ckpt_path = os.path.join(args.save_dir, f"model_{tag}_round_{r}.pth")
            torch.save(global_state, ckpt_path)

    print("Done. Metrics:", metrics_path)

if __name__ == "__main__":
    main()
