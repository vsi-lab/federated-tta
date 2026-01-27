import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import models
from tqdm import tqdm

# Load CIFAR-10-C fog corruption
data = np.load('CIFAR-10-C/fog.npy')  # shape: (10000, 32, 32, 3)
labels = np.load('CIFAR-10-C/labels.npy')  # shape: (10000,)

# Normalize like CIFAR-10
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
])

# Apply transform to each image
data = torch.stack([transform(img) for img in data])
labels = torch.tensor(labels)

# Create DataLoader
dataset = torch.utils.data.TensorDataset(data, labels)
loader = torch.utils.data.DataLoader(dataset, batch_size=100, shuffle=False)

# Load trained model
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = models.resnet18(num_classes=10)
model.load_state_dict(torch.load("cifar10_resnet18.pth", map_location=device))
model.to(device)
model.eval()

# Loss function
criterion = nn.CrossEntropyLoss()

# Evaluate accuracy and loss
correct = 0
total = 0
total_loss = 0.0
with torch.no_grad():
    for inputs, targets in tqdm(loader, desc="Evaluating on fog"):
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * targets.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)

accuracy = 100. * correct / total
avg_loss = total_loss / total

print(f"👌🏼 Accuracy on CIFAR-10-C (fog): {accuracy:.2f}%")
print(f"📉 Average Loss: {avg_loss:.4f}")
