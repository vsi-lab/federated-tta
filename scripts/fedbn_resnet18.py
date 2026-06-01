import os, json, copy, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader, Subset, TensorDataset
from tqdm import tqdm

# Non-IID helpers live in repo root
from noniid_utils import dirichlet_partition, volume_imbalance


# -----------------------------
# Utils
# -----------------------------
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


# -----------------------------
# Model / Data
# -----------------------------
def build_model(device):
    # CIFAR-10: tweak stem for 32x32 (3x3 conv, no maxpool)
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(device)

def get_cifar10_train_dataset(root="./data"):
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

def make_client_loaders_from_indices(dataset, client_indices, batch_size=128):
    loaders = []
    sizes = []
    for idx in client_indices:
        subset = Subset(dataset, idx)
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        loaders.append(loader)
        sizes.append(len(subset))
    return loaders, sizes

def get_fog_loader(batch_size=100):
    """
    CIFAR-10-C fog corruption loader.
    Expects:
      CIFAR-10-C/fog.npy
      CIFAR-10-C/labels.npy
    """
    data = np.load("CIFAR-10-C/fog.npy")       # (10000, 32, 32, 3)
    labels = np.load("CIFAR-10-C/labels.npy")  # (10000,)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    x = torch.stack([transform(img) for img in data])
    y = torch.tensor(labels, dtype=torch.long)

    ds = TensorDataset(x, y)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return loader


# -----------------------------
# Non-IID split (resampled every round)
# -----------------------------
def sample_client_indices(dataset, num_clients, noniid_mode="iid", alpha=0.5, min_size=100, max_size=2000):
    labels = np.array(dataset.targets)

    if noniid_mode == "iid":
        idx = np.random.permutation(len(dataset))
        splits = np.array_split(idx, num_clients)
        return [s.tolist() for s in splits]

    if noniid_mode == "dirichlet":
        return dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)

    if noniid_mode == "volume":
        base = sample_client_indices(dataset, num_clients=num_clients, noniid_mode="iid")
        return volume_imbalance(base, min_size=min_size, max_size=max_size)

    if noniid_mode == "integrated":
        client_indices = dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)
        return volume_imbalance(client_indices, min_size=min_size, max_size=max_size)

    raise ValueError(f"Unknown noniid_mode: {noniid_mode}")


# -----------------------------
# Train / Eval
# -----------------------------
def train_one_epoch(model, loader, device, lr=1e-3):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

    total_loss = 0.0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        bs = targets.size(0)
        total_loss += loss.item() * bs
        total += bs

    return total_loss / max(total, 1)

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
        total_loss += loss.item() * bs
        total += bs
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()

    acc = 100.0 * correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return acc, avg_loss


# -----------------------------
# FedBN aggregation: aggregate NON-BN params only
# -----------------------------
def is_bn_key(k: str) -> bool:
    # Covers BatchNorm weights/bias + running stats + num_batches_tracked
    return ("bn" in k) or ("running_mean" in k) or ("running_var" in k) or ("num_batches_tracked" in k)

def fedbn_aggregate(global_state, client_states, client_sizes):
    """
    Aggregate only non-BN params into global_state.
    BN params are NOT aggregated (kept client-specific).
    """
    new_state = copy.deepcopy(global_state)
    total = float(sum(client_sizes))

    for k in new_state.keys():
        if is_bn_key(k):
            # keep whatever global has (will be overwritten per client when we sync)
            continue

        new_state[k] = sum(
            (client_states[i][k].float() * (client_sizes[i] / total))
            for i in range(len(client_states))
        ).type_as(new_state[k])

    return new_state

def sync_global_to_client_nonbn(client_state, global_state):
    """
    Copy global non-BN params into a client's state (leave BN keys untouched).
    """
    out = copy.deepcopy(client_state)
    for k, v in global_state.items():
        if is_bn_key(k):
            continue
        out[k] = v
    return out


# -----------------------------
# Main
# -----------------------------
def main():
    set_seed()

    parser = argparse.ArgumentParser()
    parser.add_argument("--num_clients", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--save_every", type=int, default=5)

    # non-IID controls
    parser.add_argument("--noniid_mode", type=str, default="iid",
                        choices=["iid", "dirichlet", "volume", "integrated"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--min_size", type=int, default=100)
    parser.add_argument("--max_size", type=int, default=2000)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # output naming
    exp_name = f"fedbn_{args.noniid_mode}"
    if args.noniid_mode in ["dirichlet", "integrated"]:
        exp_name += f"_a{args.alpha}"
    if args.noniid_mode in ["volume", "integrated"]:
        exp_name += f"_v{args.min_size}-{args.max_size}"

    out_dir = f"exp_checkpoints/checkpoints_{exp_name}"
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    if not os.path.exists(metrics_path):
        open(metrics_path, "w").close()

    # dataset & eval
    train_dataset = get_cifar10_train_dataset(root="./data")
    fog_loader = get_fog_loader()

    # init global model from pretrained
    global_model = build_model(device)
    global_model.load_state_dict(torch.load("cifar10_resnet18.pth", map_location=device))
    global_state = copy.deepcopy(global_model.state_dict())

    # init client states (each has its own BN)
    client_states = [copy.deepcopy(global_state) for _ in range(args.num_clients)]

    for r in range(1, args.rounds + 1):
        # Hunmin requirement: resample split every round
        client_indices = sample_client_indices(
            dataset=train_dataset,
            num_clients=args.num_clients,
            noniid_mode=args.noniid_mode,
            alpha=args.alpha,
            min_size=args.min_size,
            max_size=args.max_size
        )
        client_loaders, client_sizes = make_client_loaders_from_indices(
            train_dataset, client_indices, batch_size=128
        )

        updated_client_states = []
        client_losses = []

        # ---- local training on each client ----
        for c in range(args.num_clients):
            # sync global non-BN -> client (keep client's BN)
            client_states[c] = sync_global_to_client_nonbn(client_states[c], global_state)

            model = build_model(device)
            model.load_state_dict(client_states[c])

            loss = 0.0
            for _ in range(args.local_epochs):
                loss = train_one_epoch(model, client_loaders[c], device)

            client_losses.append(loss)
            updated_client_states.append(copy.deepcopy(model.state_dict()))

        # update global (aggregate only non-BN)
        global_state = fedbn_aggregate(global_state, updated_client_states, client_sizes)
        global_model.load_state_dict(global_state)

        # persist updated client states (with their BN)
        client_states = updated_client_states

        # evaluate each client on fog (each with its own BN), report mean
        fog_accs = []
        fog_losses = []
        for c in range(args.num_clients):
            m = build_model(device)
            m.load_state_dict(client_states[c])
            acc, loss = eval_fog(m, fog_loader, device)
            fog_accs.append(acc)
            fog_losses.append(loss)

        fog_acc_mean = float(np.mean(fog_accs))
        fog_loss_mean = float(np.mean(fog_losses))

        ckpt = None
        if (r % args.save_every == 0) or (r == args.rounds):
            ckpt = os.path.join(out_dir, f"round_{r:03d}.pth")
            atomic_torch_save(global_state, ckpt)

        log = {
            "round": r,
            "fog_acc_mean": fog_acc_mean,
            "fog_loss_mean": fog_loss_mean,
            "fog_acc_clients": fog_accs,
            "fog_loss_clients": fog_losses,
            "client_loss": client_losses,
            "checkpoint": ckpt,
            "noniid_mode": args.noniid_mode,
            "alpha": args.alpha,
            "min_size": args.min_size,
            "max_size": args.max_size
        }

        print(f"[FedBN {args.noniid_mode} Round {r:03d}] fog_acc_mean={fog_acc_mean:.2f}% "
              f"(clients: {', '.join([f'{a:.2f}' for a in fog_accs])})")

        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

    print("FedBN complete. Metrics:", metrics_path)


if __name__ == "__main__":
    main()
