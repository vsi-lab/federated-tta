import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
from tqdm import tqdm

# ✅ Device configuration
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Using device:", device)

# ✅ Load pretrained weights and transforms
weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
transform_train = weights.transforms()
transform_test = weights.transforms()

# ✅ CIFAR-10 dataset
trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True, num_workers=0)

testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
testloader = torch.utils.data.DataLoader(testset, batch_size=100, shuffle=False, num_workers=0)

# ✅ Model setup
model = convnext_tiny(weights=weights)
model.classifier[2] = nn.Linear(model.classifier[2].in_features, 10)
model.to(device)

# ✅ Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ✅ Training loop (short for demo)
for epoch in range(2):  # Use more epochs for real training
    model.train()
    running_loss = 0.0
    for inputs, targets in tqdm(trainloader, desc=f"Epoch {epoch+1}/2"):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

# ✅ Save model
torch.save(model.state_dict(), "cifar10_convnext_tiny.pth")
print("👍🏼 Saved: cifar10_convnext_tiny.pth")
