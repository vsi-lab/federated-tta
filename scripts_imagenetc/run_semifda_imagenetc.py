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

def extract_features(model, x):
    # torchvision resnet forward up to penultimate features
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)

    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)

    x = model.avgpool(x)
    x = torch.flatten(x, 1)
    return x

def covariance_matrix(features):
    # features: [B, D]
    if features.dim() != 2:
        raise ValueError(f"Expected 2D features, got {tuple(features.shape)}")

    n = features.size(0)
    if n <= 1:
        d = features.size(1)
        return torch.zeros((d, d), device=features.device, dtype=features.dtype)

    centered = features - features.mean(dim=0, keepdim=True)
    cov = centered.t().matmul(centered) / float(n - 1)
    return cov

@torch.no_grad()
def compute_reference_covariance(model, loader, device, max_batches=None):
    model.eval()
    feats_all = []
    for i, (x, _) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        feats = extract_features(model, x)
        feats_all.append(feats.detach().cpu())
        if max_batches is not None and (i + 1) >= max_batches:
            break

    feats_all = torch.cat(feats_all, dim=0)
    return covariance_matrix(feats_all).to(device)

def covariance_alignment_loss(model, x, ref_cov):
    feats = extract_features(model, x)
    cov = covariance_matrix(feats)

    cov = cov / (torch.trace(cov) + 1e-8)
    ref_cov_n = ref_cov / (torch.trace(ref_cov) + 1e-8)

    loss = ((cov - ref_cov_n) ** 2).mean()
    return loss


def entropy_loss(logits):
    p = torch.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-12)).sum(dim=1).mean()

def freeze_all_but_bn_affine_and_layer4(model):
    for p in model.parameters():
        p.requires_grad = False

    # train BN affine
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            if m.weight is not None:
                m.weight.requires_grad = True
            if m.bias is not None:
                m.bias.requires_grad = True

    # also train layer4 for a little more feature flexibility
    for p in model.layer4.parameters():
        p.requires_grad = True

def local_semifda_train(model, loader, ref_cov, device, local_steps=5, lr=1e-3, entropy_weight=1e-3):
    model = copy.deepcopy(model)
    freeze_all_but_bn_affine_and_layer4(model)
    model.eval()  # keep BN running stats frozen

    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) == 0:
        return model, 0.0

    opt = optim.SGD(params, lr=lr, momentum=0.9)

    total_loss = 0.0
    steps = 0

    for x, _ in loader:
        if x.size(0) < 2:
            continue

        x = x.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)

        cov_loss = covariance_alignment_loss(model, x, ref_cov)
        logits = model(x)
        ent = entropy_loss(logits)
        loss = cov_loss + entropy_weight * ent

        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
        opt.step()

        total_loss += loss.item()
        steps += 1
        if steps >= local_steps:
            break

    return model, total_loss / max(steps, 1)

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
    ap.add_argument("--local_steps", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--entropy_weight", type=float, default=1e-3)
    ap.add_argument("--ref_cov_batches", type=int, default=None)
    ap.add_argument("--save_dir", default="exp_checkpoints/checkpoints_semifda_imagenetc")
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
    if not os.path.exists(metrics_path):
        open(metrics_path, "w").close()

    global_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(device)
    global_state = copy.deepcopy(global_model.state_dict())

    # fixed reference covariance computed ONCE from initial global model on target stream
    ref_cov = compute_reference_covariance(global_model, full_loader, device, max_batches=args.ref_cov_batches)
    print("Reference covariance shape:", tuple(ref_cov.shape))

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

            local_model, avg_loss = local_semifda_train(
                local_model,
                loader,
                ref_cov,
                device,
                local_steps=args.local_steps,
                lr=args.lr,
                entropy_weight=args.entropy_weight,
            )
            client_states.append(copy.deepcopy(local_model.state_dict()))
            client_losses.append(avg_loss)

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
            "avg_client_loss": float(np.mean(client_losses)),
            "client_sizes": client_sizes,
        }
        print(f"[SemiFDA-ImageNetC {args.noniid_mode} Round {r:03d}] before={acc_before:.2f}% after={acc_after:.2f}% avg_loss={np.mean(client_losses):.4f}")
        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

        if (r % args.save_every == 0) or (r == args.rounds):
            ckpt_path = os.path.join(args.save_dir, f"model_{tag}_round_{r}.pth")
            torch.save(global_state, ckpt_path)

    print("Done. Metrics:", metrics_path)

if __name__ == "__main__":
    main()
