import os, random, copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset

# repo-root import
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from noniid_utils import dirichlet_partition, volume_imbalance

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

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

def build_resnet18_200(device, pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 200)
    return model.to(device)

def get_tiny_train_dataset():
    root = "/root/datasets/tiny-imagenet/tiny-imagenet-200/train"
    tf = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return ImageFolder(root=root, transform=tf)

def get_tiny_eval_c_dataset(corruption="fog", severity=3):
    root = f"/root/datasets/tiny-imagenet-c/{corruption}/{severity}"
    tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return ImageFolder(root=root, transform=tf)

def make_loader_from_indices(dataset, indices, batch_size=64, shuffle=True):
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=2, pin_memory=True)

def make_client_loaders(dataset, client_indices, batch_size=64):
    loaders, sizes = [], []
    for idx in client_indices:
        loaders.append(make_loader_from_indices(dataset, idx, batch_size=batch_size, shuffle=True))
        sizes.append(len(idx))
    return loaders, sizes

def sample_client_indices(dataset, num_clients, noniid_mode="iid", alpha=0.5, min_size=100, max_size=2000):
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

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    crit = nn.CrossEntropyLoss()
    total, correct = 0, 0
    total_loss = 0.0
    for x,y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)
        loss = crit(out, y)
        bs = y.size(0)
        total += bs
        total_loss += loss.item() * bs
        correct += (out.argmax(1) == y).sum().item()
    return 100.0 * correct / max(total,1), total_loss / max(total,1)

def train_one_epoch(model, loader, device, lr=1e-3, mu=0.0, global_params=None):
    model.train()
    crit = nn.CrossEntropyLoss()
    opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)

    total_loss, total = 0.0, 0
    for x,y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = crit(out, y)

        # FedProx term: (mu/2)*||w - w_global||^2
        if mu > 0.0 and global_params is not None:
            prox = 0.0
            for (name, p) in model.named_parameters():
                if p.requires_grad:
                    prox += torch.sum((p - global_params[name])**2)
            loss = loss + (mu / 2.0) * prox

        loss.backward()
        opt.step()

        bs = y.size(0)
        total += bs
        total_loss += loss.item() * bs

    return total_loss / max(total,1)

def fedavg(global_state, client_states, client_sizes):
    new_state = copy.deepcopy(global_state)
    total = float(sum(client_sizes))
    for k in new_state.keys():
        new_state[k] = sum(
            (client_states[i][k].float() * (client_sizes[i] / total))
            for i in range(len(client_states))
        ).type_as(new_state[k])
    return new_state
