import torch
import torch.nn as nn
from torchvision.models import ConvNeXt_Tiny_Weights
import numpy as np
from tqdm import tqdm
from torchvision.models import convnext_tiny
from PIL import Image

def select_severity(images, labels, severity):
    """CIFAR-10-C uses five ordered blocks of 10,000 examples."""
    if severity not in range(1, 6):
        raise ValueError("severity must be 1 through 5")
    if len(images) != 50000 or len(labels) not in (10000, 50000):
        raise ValueError("Expected 50,000 images and 10,000 or 50,000 labels")
    start = (severity - 1) * 10000
    block = slice(start, start + 10000)
    return images[block], labels if len(labels) == 10000 else labels[block]


def main():
    # Device
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    # CIFAR-10-C corruption
    corruption = "fog"
    severity = 3

    # Load corrupted data
    data = np.load(f"./CIFAR-10-C/{corruption}.npy")
    labels = np.load("./CIFAR-10-C/labels.npy")

    data, labels = select_severity(data, labels, severity)
    transform = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.transforms()

    # Load model
    model = convnext_tiny(weights=None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 10)
    model.load_state_dict(torch.load("cifar10_convnext_tiny.pth", map_location=device))
    model.to(device)
    model.eval()

    # Loss function
    criterion = nn.CrossEntropyLoss()

    # Evaluate
    correct = 0
    total_loss = 0.0

    with torch.no_grad():
        for i in tqdm(range(len(data)), desc=f"Evaluating on {corruption} (severity {severity})"):
            img = Image.fromarray(data[i].astype(np.uint8))
            img = transform(img).unsqueeze(0).to(device)
            label = int(labels[i])
            target = torch.tensor([label]).to(device)

            output = model(img)
            loss = criterion(output, target)
            total_loss += loss.item()

            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    accuracy = 100. * correct / len(data)
    avg_loss = total_loss / len(data)

    print(f"👌🏼 Accuracy on CIFAR-10-C ({corruption}, severity {severity}): {accuracy:.2f}%")
    print(f"📉 Average Loss: {avg_loss:.4f}")


if __name__ == "__main__":
    main()
