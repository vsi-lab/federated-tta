# FedTTA on CIFAR-10-C

Hunmin Lee, Tanya Evita George and Eungjoo Lee. *FedTTA: Enabling Robust Federated Test-Time Adaptation in Adverse Weather for Distributed Surveillance*. [SPIE Real-Time Image Processing and Deep Learning, 2026](https://spie.org/DS26/conferencedetails/real-time-image-processing-and-deep-learning).

This implementation trains a CIFAR-style ResNet-18 on clean CIFAR-10 and evaluates
FedAvg, FedBN and FedAvg followed by Tent-style test-time adaptation
(the FedTTA runner) on CIFAR-10-C fog. The three clients train on a seeded
random split of the clean training set. The adaptation step runs on one
shared evaluation stream. Clients do not exchange test-time updates.

## Quick start

Run from the repository root in a virtual environment. Install a compatible
PyTorch and torchvision pair for your device.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python train_resnet18.py
```

Training downloads CIFAR-10 to data/ and writes cifar10_resnet18.pth.
Reuse that same checkpoint for all comparisons. Extract fog.npy and
labels.npy from [CIFAR-10-C](https://zenodo.org/records/2535967) into
CIFAR-10-C/ (50,000 images and corresponding labels).

```bash
python eval_resnet18.py
python scripts/fedavg_resnet18.py
python scripts/fedbn_resnet18.py
python scripts/fedtta_resnet18.py
```

Each runner defaults to three clients, 50 rounds, one local epoch and
SGD learning rate 0.01. The optimizer restarts each local epoch.
For a short run, pass --rounds 1. Set --local-epochs and --lr explicitly
for ablations. Each run creates a fresh runs/<method>-<id>/ directory
with metrics.jsonl and checkpoints every five rounds and on the final
round. client_loss averages each client's epoch losses.

## Interpreting results

- ResNet evaluations pool all five fog severities in file order.
- FedBN keeps all BatchNorm parameters and buffers on each client,
  including shortcut layers. It reports mean client accuracy on the same
  fog set. Each checkpoint includes the client states needed for evaluation.
- FedTTA evaluates the unadapted global model in evaluation mode, then
  adapts a copy using batch statistics and one entropy-minimization step
  per batch (Adam, 0.001). It scores that same batch after the step.
  Labels are used only for scoring during evaluation. Adaptation persists
  across batches and severities within a round. The next round starts
  from the unadapted global state. The before/after comparison includes
  the switch to batch statistics as well as the parameter updates.
- The separate ConvNeXt demo uses train_convnext_tiny.py followed by
  eval_convnext_tiny.py and reports only severity 3 by default.

## Historical results

Tracked checkpoints_*/metrics.jsonl and figures/ predate these fixes.
The previous scripts used different local epochs and learning rates
(FedAvg 20/0.001, FedBN 1/0.01, FedTTA 1/0.1). The settings of every
archived run cannot be inferred from the logs. Rerun before drawing
comparative conclusions. ImageNet-C, non-IID and additional baselines
described in earlier documentation are outside this main-branch snapshot.
