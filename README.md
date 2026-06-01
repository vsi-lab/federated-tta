# federated-tta

## Project Overview

This repository studies Federated Test-Time Adaptation (FedTTA) for image classification under distribution shifts.

The goal is to evaluate how federated learning models perform when test data is corrupted by adverse visual conditions such as fog, snow, frost, and brightness changes, and how test-time adaptation can improve robustness without accessing source training data during evaluation.

Experiments are conducted on:

- CIFAR-10 → CIFAR-10-C
- ImageNet → ImageNet-C

## Implemented Methods

### Federated Learning Baselines

- FedAvg
- FedSGD
- FedProx
- FedBN

### Federated Domain Adaptation / Robustness Baselines

- SemiFDA
- FDKD
- FedPP-UDA

### Proposed Method

- FedTTA

FedTTA uses test-time adaptation with entropy minimization and tracks both before-adaptation and after-adaptation performance.

## Experimental Setup

### Datasets

- CIFAR-10-C
- ImageNet-C

### Corruptions

- Fog
- Snow
- Frost
- Brightness

### Federation Settings

- IID
- Dirichlet / class imbalance
- Volume imbalance
- Integrated imbalance, combining class and volume imbalance

### Federation Sizes

Experiments include:

- K = 2
- K = 3
- K = 5
- K = 10

The main experiments use 5 clients, while scalability experiments evaluate multiple federation sizes.

### Metrics

The experiments log:

- Accuracy
- Loss
- Before-adaptation accuracy
- After-adaptation accuracy
- Before-adaptation loss
- After-adaptation loss
- Per-round convergence metrics

## Repository Organization

```text
scripts/              CIFAR-10-C experiment scripts
scripts_imagenetc/    ImageNet-C experiment scripts
scripts_tiny/         Tiny-ImageNet-C baseline scripts
datasets/             Dataset loading utilities
exp_checkpoints/      Experiment metrics and checkpoint result folders
figures/              Final convergence plots
logs/                 CIFAR-10-C logs
logs_imagenetc/       ImageNet-C logs
```

Large model weight files such as `.pth`, `.pt`, and `.ckpt` should not be tracked in GitHub. The repository mainly stores code, metrics, logs, summaries, and figures.

## Current Status

The repository currently includes:

- CIFAR-10-C experiments under multiple corruptions
- ImageNet-C experiments under multiple corruptions
- IID and non-IID settings
- 50-round main experiments
- 25-round scalability experiments
- FedAvg, FedSGD, FedProx, FedBN, SemiFDA, FDKD, FedPP-UDA, and FedTTA results
- Final convergence plots for CIFAR-10-C and ImageNet-C
- Organized experiment metrics under `exp_checkpoints/`

Overall, FedTTA shows stronger robustness under corrupted test distributions compared to standard federated baselines, especially under severe non-IID settings.

## Running Experiments

Example CIFAR-10-C runs:

```bash
python scripts/fedavg_resnet18.py
python scripts/fedbn_resnet18.py
python scripts/fedprox_resnet18.py
python scripts/fedsgd_resnet18.py
python scripts/fedtta_resnet18.py
```

Example ImageNet-C runs:

```bash
python scripts_imagenetc/fedbn_imagenetc.py
python scripts_imagenetc/fedtta_imagenetc.py
python scripts_imagenetc/eval_source_resnet18.py
python scripts_imagenetc/eval_source_resnet50.py
```

Example SOTA baseline runs:

```bash
python scripts/run_semifda_cifar10c.py
python scripts/run_fdkd_cifar10c.py
python scripts/run_fedppuda_cifar10c.py
python scripts_imagenetc/run_semifda_imagenetc.py
python scripts_imagenetc/run_fedppuda_imagenetc.py
```

## Results

Result summaries are available in:

```text
sota_results.md
imagenetc_results_iidnoniid.md
exp_checkpoints/
figures/
```

Final convergence plots are stored in:

```text
figures/convergence_cifar10c_fog_4x2_8models.png
figures/convergence_imagenetc_fog_4x2_8models.png
```
