import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

def build_imagenet_c_dataset(root, corruption="fog", severity=3):
    """
    ImageNet-C folder structure:
      root/<corruption>/<severity>/<synset>/*.JPEG
    Example:
      /root/datasets/imagenet-c/fog/3/n01440764/*.JPEG
    """
    severity = str(severity)
    path = os.path.join(root, corruption, severity)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"ImageNet-C path not found: {path}")

    tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    ds = datasets.ImageFolder(path, transform=tfm)
    return ds

def build_loader(root, corruption="fog", severity=3, batch_size=128, num_workers=8, shuffle=False):
    ds = build_imagenet_c_dataset(root, corruption, severity)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    return ds, loader
