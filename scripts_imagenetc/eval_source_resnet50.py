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
    ap.add_argument("--corruption", default="fog")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=100)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader, meta = choose_eval_loader("imagenetc", args.corruption, args.severity, batch_size=args.batch_size)
    print("Eval meta:", meta)

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2).to(device)
    acc, loss = evaluate(model, loader, device)
    print(f"[SOURCE] resnet50 imagenetc:{args.corruption}:s{args.severity} acc={acc:.2f}% loss={loss:.4f}")

if __name__ == "__main__":
    main()
