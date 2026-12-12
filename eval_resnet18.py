import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from tqdm import tqdm

def main():
    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Load CIFAR-10-C fog corruption
    data = np.load('CIFAR-10-C/fog.npy')      # (50000, 32, 32, 3)
    labels = np.load('CIFAR-10-C/labels.npy') # (50000,)

    # Normalize like CIFAR-10
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465),
                             (0.2470, 0.2435, 0.2616)),
    ])

    # Apply transform to each image
    data = torch.stack([transform(img) for img in data])
    labels = torch.tensor(labels, dtype=torch.long)

    # Create DataLoader
    dataset = torch.utils.data.TensorDataset(data, labels)
    loader = torch.utils.data.DataLoader(dataset, batch_size=100, shuffle=False, num_workers=2, pin_memory=True)

    # Load trained model (must match CIFAR-ResNet stem)
    model = models.resnet18(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.to(device)

    state = torch.load("cifar10_resnet18.pth", map_location=device)
    model.load_state_dict(state)
    model.eval()

    criterion = nn.CrossEntropyLoss()

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc="Evaluating on fog"):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * targets.size(0)
            predicted = outputs.argmax(dim=1)
            correct += (predicted == targets).sum().item()
            total += targets.size(0)

    accuracy = 100.0 * correct / total
    avg_loss = total_loss / total

    print(f"👌🏼 Accuracy on CIFAR-10-C (fog): {accuracy:.2f}%")
    print(f"📉 Average Loss: {avg_loss:.4f}")

if __name__ == "__main__":
    main()
