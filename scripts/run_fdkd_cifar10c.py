import os, json, copy, random, argparse
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torchvision import models
from torch.utils.data import DataLoader, Subset, TensorDataset

import sys
sys.path.append(".")

from noniid_utils import dirichlet_partition, volume_imbalance
from fdkd_utils import local_fdkd_train


SEED = 42
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(device):
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(device)


def get_cifar10_train_dataset(root="./data"):
    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),
                             (0.2470,0.2435,0.2616))
    ])
    return torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=transform)


def get_fog_loader(batch_size=100):
    data = np.load("CIFAR-10-C/fog.npy")
    labels = np.load("CIFAR-10-C/labels.npy")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914,0.4822,0.4465),
                             (0.2470,0.2435,0.2616))
    ])

    x = torch.stack([transform(img) for img in data])
    y = torch.tensor(labels, dtype=torch.long)

    return DataLoader(TensorDataset(x,y), batch_size=batch_size, shuffle=False)


def eval_fog(model, loader, device):
    model.eval()
    correct = total = 0

    with torch.no_grad():
        for x,y in loader:
            x,y = x.to(device), y.to(device)
            out = model(x)
            pred = out.argmax(1)
            correct += (pred==y).sum().item()
            total += y.size(0)

    return 100.0 * correct / total


def sample_indices(dataset, num_clients, mode, alpha, min_size, max_size):
    labels = np.array(dataset.targets)

    if mode=="iid":
        idx = np.random.permutation(len(dataset))
        return [s.tolist() for s in np.array_split(idx, num_clients)]

    if mode=="dirichlet":
        return dirichlet_partition(labels, num_clients, alpha)

    if mode=="volume":
        base = sample_indices(dataset, num_clients, "iid", alpha, min_size, max_size)
        return volume_imbalance(base, min_size, max_size)

    if mode=="integrated":
        idx = dirichlet_partition(labels, num_clients, alpha)
        return volume_imbalance(idx, min_size, max_size)


def fedavg(global_state, client_states):
    new_state = copy.deepcopy(global_state)
    for k in new_state:
        new_state[k] = sum([cs[k] for cs in client_states]) / len(client_states)
    return new_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--eval_batch_size", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)

    parser.add_argument("--noniid_mode", type=str, default="iid")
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

    train_dataset = get_cifar10_train_dataset()
    fog_loader = get_fog_loader(args.eval_batch_size)

    global_model = build_model(device)
    global_model.load_state_dict(torch.load("cifar10_resnet18.pth", map_location=device))
    global_state = global_model.state_dict()

    for r in range(1, args.rounds+1):

        before_acc = eval_fog(global_model, fog_loader, device)

        client_indices = sample_indices(
            train_dataset, args.num_clients,
            args.noniid_mode, args.alpha,
            args.min_size, args.max_size
        )

        client_states = []
        losses = []

        for idx in client_indices:
            loader = DataLoader(Subset(train_dataset, idx),
                                batch_size=args.batch_size, shuffle=True)

            student = build_model(device)
            student.load_state_dict(global_state)

            teacher = copy.deepcopy(global_model)

            loss = local_fdkd_train(
                student, teacher, loader, device,
                args.local_epochs, args.lr
            )

            client_states.append(student.state_dict())
            losses.append(loss)

        global_state = fedavg(global_state, client_states)
        global_model.load_state_dict(global_state)

        after_acc = eval_fog(global_model, fog_loader, device)

        print(f"[Round {r:03d}] before_acc={before_acc:.2f} after_acc={after_acc:.2f}")

        with open(metrics_path, "a") as f:
            f.write(json.dumps({
                "round": r,
                "before_acc": before_acc,
                "after_acc": after_acc,
                "avg_loss": float(np.mean(losses))
            })+"\n")


if __name__=="__main__":
    main()
