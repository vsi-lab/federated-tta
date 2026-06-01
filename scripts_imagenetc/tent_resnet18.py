import argparse, copy
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from datasets.choose_data import choose_eval_loader

def entropy_loss(logits):
    p = torch.softmax(logits, dim=1)
    return -(p * torch.log(p + 1e-12)).sum(dim=1).mean()

@torch.no_grad()
def eval_acc(model, loader, device):
    model.eval()
    correct = total = 0
    for x,y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        out = model(x)
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / max(total, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corruption", default="fog")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=100)
    ap.add_argument("--steps", type=int, default=200)   # number of minibatches to adapt on
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader, meta = choose_eval_loader("imagenetc", args.corruption, args.severity, batch_size=args.batch_size)
    print("Eval meta:", meta)

    # Start from ImageNet-pretrained ResNet-18
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1).to(device)

    acc_before = eval_acc(model, loader, device)

    # Adapt by entropy minimization (no labels)
    model.train()
    opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)

    step = 0
    for x,_ in loader:
        x = x.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = entropy_loss(logits)
        loss.backward()
        opt.step()
        step += 1
        if step >= args.steps:
            break

    acc_after = eval_acc(model, loader, device)
    print(f"[TENT] resnet18 imagenetc:{args.corruption}:s{args.severity} before={acc_before:.2f}% after={acc_after:.2f}% steps={args.steps} lr={args.lr}")

if __name__ == "__main__":
    main()
