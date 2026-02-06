# federated-tta


---

## Project Overview

This repository investigates **Federated Test-Time Adaptation (FedTTA)** for image classification under distribution shifts, with a focus on adverse visual conditions (e.g., fog). The goal is to study how federated learning models can adapt at test time to unseen corruptions without accessing source data.

Experiments are conducted on **CIFAR-10 → CIFAR-10-C (fog)** using a ResNet-18 backbone adapted for CIFAR-style inputs.

---

## Implemented Methods

The following federated baselines and adaptation methods are currently implemented:

- **FedAvg**  
  Standard federated averaging with configurable local epochs.

- **FedBN**  
  Federated learning with batch normalization layers kept client-specific.

- **FedProx**  
  Federated optimization with proximal regularization to mitigate client drift.

- **FedTTA (Tent-style)**  
  Federated test-time adaptation using entropy minimization at inference time.

All methods share the same backbone architecture and data splits to ensure fair comparison.

---

## Experimental Setup

- **Backbone**: ResNet-18 (CIFAR-style stem)
- **Dataset**: CIFAR-10 (training) → CIFAR-10-C (fog corruption, evaluation)
- **Clients**: 3
- **Evaluation**: Global model accuracy on fog-corrupted test data
- **Metrics**: Accuracy and loss logged per global round

---

## Current Status

- FedAvg, FedBN, and FedTTA baselines are complete.
- FedProx baseline is implemented and under evaluation.
- Initial results indicate that **test-time adaptation substantially improves robustness under fog corruption** compared to optimization-based federated baselines.
- FedProx was evaluated up to ~25 rounds (μ = 0.01) and showed significantly lower robustness under fog corruption compared to FedAvg and FedTTA.


---

## Running Experiments

From the repository root:

```bash
python scripts/fedavg_resnet18.py
python scripts/fedbn_resnet18.py
python scripts/fedtta_resnet18.py
python scripts/fedprox_resnet18.py
