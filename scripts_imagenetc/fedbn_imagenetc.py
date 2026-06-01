import argparse, torch
import torch.nn as nn
from torchvision import models
from datasets.choose_data import choose_eval_loader

def set_bn_train_only(m):
    if isinstance(m, nn.BatchNorm2d):
        m.train()

@torch.no_grad()
def bn_adapt(model, loader, device, num_batches=50):
    model.eval()
    model.apply(set_bn_train_only)
    for i,(x,_) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        _ = model(x)
        if i+1 >= num_batches:
            break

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
    ap.add_argument("--adapt_batches", type=int, default=50)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader, meta = choose_eval_loader("imagenetc", args.corruption, args.severity, batch_size=args.batch_size)
    print("Eval meta:", meta)

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(device)

    acc0, _ = evaluate(model, loader, device)
    bn_adapt(model, loader, device, num_batches=args.adapt_batches)
    acc1, loss1 = evaluate(model, loader, device)

    print(f"[FedBN (BN-adapt)] imagenetc:{args.corruption}:s{args.severity} before={acc0:.2f}% after={acc1:.2f}% loss={loss1:.4f}")

if __name__ == "__main__":
    main()
