import os
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder

# Normalizations
_CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR_STD  = (0.2470, 0.2435, 0.2616)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD  = (0.229, 0.224, 0.225)

def choose_eval_loader(
    dataset: str,
    corruption: str,
    severity: int = 3,
    batch_size: int = 100,
    num_workers: int = 2,
    pin_memory: bool = True,
    imagenetc_root: str = "/root/datasets/imagenet-c",
):
    """
    Returns: (loader, meta)
      meta = dict with keys: num_classes, input_size, norm, dataset, corruption, severity
    """

    dataset = dataset.lower()

    if dataset == "cifar10c":
        # expects: CIFAR-10-C/<corruption>.npy and CIFAR-10-C/labels.npy in repo root
        data_path = os.path.join("CIFAR-10-C", f"{corruption}.npy")
        labels_path = os.path.join("CIFAR-10-C", "labels.npy")

        data = np.load(data_path)          # (10000, 32, 32, 3) uint8
        labels = np.load(labels_path)      # (10000,)

        tfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(_CIFAR_MEAN, _CIFAR_STD),
        ])

        x = torch.stack([tfm(img) for img in data])
        y = torch.tensor(labels, dtype=torch.long)
        ds = TensorDataset(x, y)

        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)

        meta = {
            "dataset": "cifar10c",
            "corruption": corruption,
            "severity": None,
            "num_classes": 10,
            "input_size": 32,
            "norm": {"mean": _CIFAR_MEAN, "std": _CIFAR_STD},
        }
        return loader, meta

    if dataset == "imagenetc":
        # expects: imagenetc_root/<corruption>/<severity>/<class>/*.JPEG
        sev = int(severity)
        root = os.path.join(imagenetc_root, corruption, str(sev))

        tfm = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
        ])

        ds = ImageFolder(root=root, transform=tfm)

        loader = DataLoader(ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)

        meta = {
            "dataset": "imagenetc",
            "corruption": corruption,
            "severity": sev,
            "num_classes": len(ds.classes),   # should be 1000
            "input_size": 224,
            "norm": {"mean": _IMAGENET_MEAN, "std": _IMAGENET_STD},
            "root": root,
        }
        return loader, meta

    raise ValueError(f"Unknown dataset='{dataset}'. Use 'cifar10c' or 'imagenetc'.")
