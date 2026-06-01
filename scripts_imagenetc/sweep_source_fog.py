import argparse, torch
import torch.nn as nn
from torchvision import models
from datasets.choose_data import choose_eval_loader

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    crit = nn.CrossEntropyLoss()
    correct = total = 0
    total_loss = 0.0
    for x,y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)
        loss = crit(out, y)
        bs = y.size(0)
        total_loss += loss.item()*bs
        total += bs
        correct += (out.argmax(1) == y).sum().item()
    return 100.0*correct/max(total,1), total_loss/max(total,1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch_size", type=int, default=100)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    r18 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(device)
    r50 = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2).to(device)

    print("corruption,severity,resnet18_acc,resnet18_loss,resnet50_acc,resnet50_loss")
    for sev in [1,2,3,4,5]:
        loader, _ = choose_eval_loader("imagenetc", "fog", sev, batch_size=args.batch_size)
        a18, l18 = evaluate(r18, loader, device)
        a50, l50 = evaluate(r50, loader, device)
        print(f"fog,{sev},{a18:.2f},{l18:.4f},{a50:.2f},{l50:.4f}")

if __name__ == "__main__":
    main()
