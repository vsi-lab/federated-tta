import os, json, copy, random, argparse, sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader, Subset, TensorDataset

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

def atomic_torch_save(state, path):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)

def build_model(device):
    # CIFAR-style ResNet18 head (10 classes)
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
    return torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=transform)

def make_client_loaders_from_indices(train_dataset, client_indices, batch_size=128):
    loaders, sizes = [], []
    for idx in client_indices:
        subset = Subset(train_dataset, idx)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
        loaders.append(loader)
        sizes.append(len(subset))
    return loaders, sizes

def sample_client_indices(dataset, num_clients, noniid_mode="iid", alpha=0.5,
                          min_size=100, max_size=2000):
    labels = np.array(dataset.targets)

    if noniid_mode == "iid":
        all_idx = np.random.permutation(len(dataset))
        return [x.tolist() for x in np.array_split(all_idx, num_clients)]

    if noniid_mode == "dirichlet":
        return dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)

    if noniid_mode == "volume":
        all_idx = np.random.permutation(len(dataset))
        base = [x.tolist() for x in np.array_split(all_idx, num_clients)]
        return volume_imbalance(base, min_size=min_size, max_size=max_size)

    if noniid_mode == "integrated":
        client_indices = dirichlet_partition(labels, num_clients=num_clients, alpha=alpha)
        return volume_imbalance(client_indices, min_size=min_size, max_size=max_size)

    raise ValueError(f"Unknown noniid_mode: {noniid_mode}")

# --- KEEP THIS (COMMENTED) FOR REFERENCE / BACKWARD COMPAT ---
'''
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
'''
# ------------------------------------------------------------

def get_eval_loader(eval_dataset="cifar10c", corruption="fog", severity=3, batch_size=100):
    """
    Unified corruption evaluation loader:
      - cifar10c ignores severity (kept for a consistent CLI)
      - imagenetc uses severity (1..5)
    """
    loader, meta = choose_eval_loader(
        dataset=eval_dataset,
        corruption=corruption,
        severity=severity,
        batch_size=batch_size
    )
    print("Eval meta:", meta)
    return loader, meta

def train_one_epoch(model, loader, device, lr=1e-3):
    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)

    total_loss, total = 0.0, 0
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
def eval_corruption(model, loader, device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    correct, total, total_loss = 0, 0, 0.0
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

def fedavg(global_state, client_states, client_sizes):
    new_state = copy.deepcopy(global_state)
    total = float(sum(client_sizes))
    for k in new_state.keys():
        new_state[k] = sum(
            (client_states[i][k].float() * (client_sizes[i] / total))
            for i in range(len(client_states))
        ).type_as(new_state[k])
    return new_state

def main():
    set_seed()

    parser = argparse.ArgumentParser()
    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--local_epochs", type=int, default=1)  # FedSGD = LE=1
    parser.add_argument("--save_every", type=int, default=5)

    parser.add_argument("--noniid_mode", type=str, default="iid",
                        choices=["iid", "dirichlet", "volume", "integrated"])
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--min_size", type=int, default=100)
    parser.add_argument("--max_size", type=int, default=2000)

    # unified eval switches
    parser.add_argument("--eval_dataset", type=str, default="cifar10c",
                        choices=["cifar10c", "imagenetc"])
    parser.add_argument("--corruption", type=str, default="fog")
    parser.add_argument("--severity", type=int, default=3)   # only used for imagenetc
    parser.add_argument("--eval_batch_size", type=int, default=100)

    # model checkpoint
    parser.add_argument("--model_ckpt", type=str, default="cifar10_resnet18.pth")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    exp_name = f"fedsgd_le{args.local_epochs}_{args.noniid_mode}"
    if args.noniid_mode in ["dirichlet", "integrated"]:
        exp_name += f"_a{args.alpha}"
    if args.noniid_mode in ["volume", "integrated"]:
        exp_name += f"_v{args.min_size}-{args.max_size}"

    # include eval dataset info in out_dir so runs don’t overwrite each other
    exp_name += f"__eval-{args.eval_dataset}-{args.corruption}"
    if args.eval_dataset == "imagenetc":
        exp_name += f"-s{args.severity}"

    out_dir = f"exp_checkpoints/checkpoints_{exp_name}"
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    if not os.path.exists(metrics_path):
        open(metrics_path, "w").close()

    train_dataset = get_cifar10_train_dataset(root="./data")

    # corruption eval loader (CIFAR-10-C or ImageNet-C)
    eval_loader, eval_meta = get_eval_loader(
        eval_dataset=args.eval_dataset,
        corruption=args.corruption,
        severity=args.severity,
        batch_size=args.eval_batch_size
    )

    global_model = build_model(device)
    global_model.load_state_dict(torch.load(args.model_ckpt, map_location=device))
    global_state = copy.deepcopy(global_model.state_dict())

    for r in range(1, args.rounds + 1):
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

        client_states, client_losses = [], []
        for c in range(args.num_clients):
            model = build_model(device)
            model.load_state_dict(global_state)

            loss = 0.0
            for _ in range(args.local_epochs):
                loss = train_one_epoch(model, client_loaders[c], device)

            client_losses.append(loss)
            client_states.append(copy.deepcopy(model.state_dict()))

        global_state = fedavg(global_state, client_states, client_sizes)
        global_model.load_state_dict(global_state)

        eval_acc, eval_loss = eval_corruption(global_model, eval_loader, device)

        ckpt = None
        if (r % args.save_every == 0) or (r == args.rounds):
            ckpt = os.path.join(out_dir, f"round_{r:03d}.pth")
            atomic_torch_save(global_state, ckpt)

        log = {
            "round": r,
            "eval_acc": eval_acc,
            "eval_loss": eval_loss,
            "eval_meta": eval_meta,
            "client_loss": client_losses,
            "client_sizes": client_sizes,
            "checkpoint": ckpt,
            "noniid_mode": args.noniid_mode,
            "alpha": args.alpha,
            "min_size": args.min_size,
            "max_size": args.max_size,
            "model_ckpt": args.model_ckpt,
        }

        tag = f"{args.eval_dataset}:{args.corruption}"
        if args.eval_dataset == "imagenetc":
            tag += f":s{args.severity}"
        print(f"[FedSGD {args.noniid_mode} Round {r:03d}] {tag}_acc={eval_acc:.2f}%")

        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

    print("FedSGD complete. Metrics:", metrics_path)

if __name__ == "__main__":
    main()
