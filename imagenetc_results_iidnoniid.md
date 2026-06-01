# ImageNet-C Results (IID)

Setup:
- Dataset: ImageNet-C
- Corruption: fog
- Severity: 3
- Clients: 5
- Base model: torchvision ResNet-18 (ImageNet1K pretrained)
- Note: Option 1 (no ImageNet-train) — eval-only / adaptation-only baselines

## FedBN (single-shot BN adaptation)
- Before: 33.49%
- After: 49.64%

## FedBN (round-based BN adaptation, resample clients every round)
- Rounds: 50
- Round 50 before: 52.38%
- Round 50 after: 52.53%
- Metrics: checkpoints_fedbn_imagenetc_rounds/metrics_fog_s3.jsonl

## FedTTA (entropy minimization + federated aggregation, resample clients every round)
- Rounds: 50
- Round 50 before: 55.93%
- Round 50 after: 55.99%
- Metrics: checkpoints_fedtta_imagenetc/metrics_fog_s3.jsonl

## Source-only (no adaptation)
- Model: torchvision ResNet-18 (ImageNet1K pretrained)
- imagenetc:fog severity 3 accuracy: 33.49%

## Source-only (no adaptation) — ResNet-50
- Model: torchvision ResNet-50 (ImageNet1K pretrained)
- imagenetc:fog severity 3 accuracy: 61.58%
- loss: 2.2145

## Source-only fog severity sweep (ImageNet-C)
Accuracy / loss for pretrained models (no adaptation).

| Severity | ResNet-18 Acc (%) | ResNet-18 Loss | ResNet-50 Acc (%) | ResNet-50 Loss |
|---:|---:|---:|---:|---:|
| 1 | 50.67 | 2.1785 | 69.78 | 1.8356 |
| 2 | 43.37 | 2.5890 | 66.88 | 1.9595 |
| 3 | 33.49 | 3.2510 | 61.58 | 2.2145 |
| 4 | 26.90 | 3.8107 | 54.78 | 2.5714 |
| 5 | 13.41 | 5.3191 | 38.20 | 3.5260 |

## TENT (single-model entropy minimization, non-federated)
- [TENT] resnet18 imagenetc:fog:s3 before=33.49% after=50.63% steps=200 lr=0.0001

---

# ImageNet-C Non-IID Smoke Tests (fog s3, 5 rounds)

These are quick 5-round sanity checks (not final 50-round results).

## FedBN-rounds (5 rounds)
- dirichlet (α=0.5): Round 5 after = 52.41%
- volume (100–2000): Round 5 after = 52.44%
- integrated (α=0.5 + 100–2000): Round 5 after = 52.46%

## FedTTA (5 rounds)
- dirichlet (α=0.5): Round 5 after = 52.26%
- volume (100–2000): Round 5 after = 52.20%
- integrated (α=0.5 + 100–2000): Round 5 after = 52.26%

---

# ImageNet-C Non-IID Results (fog s3, 5 clients, 50 rounds)

Non-IID partition is **re-sampled every global round**.

## Source-only (ImageNet-pretrained)

**Single-model**
- ResNet18, fog s3: **33.49%**
- ResNet50, fog s3: **61.58%**

**Fog severity sweep (s1–s5)**
- ResNet18: s1 **50.67%**, s2 **43.37%**, s3 **33.49%**, s4 **26.90%**, s5 **13.41%**
- ResNet50: s1 **69.78%**, s2 **66.88%**, s3 **61.58%**, s4 **54.78%**, s5 **38.20%**

**Client-wise source-only (ResNet50, fog s3)**
- dirichlet (α=0.5): weighted_acc **61.58%**
- volume (100–2000): weighted_acc **61.68%**
- integrated (α=0.5 + 100–2000): weighted_acc **60.54%**

## FedBN-rounds (50 rounds)
- Dirichlet (α=0.5): Round 50 before = 52.56%, after = 52.41%
- Volume (100–2000): Round 50 before = 52.47%, after = 52.54%
- Integrated (α=0.5 + 100–2000): Round 50 before = 52.65%, after = 52.56%

## FedTTA (50 rounds)
- Dirichlet (α=0.5): Round 50 before = 55.95%, after = 56.01%
- Volume (100–2000): Round 50 before = 55.90%, after = 55.94%
- Integrated (α=0.5 + 100–2000): Round 50 before = 55.90%, after = 55.89%

## TENT (client-wise, local-only; no server aggregation) — Non-IID (fog s3)
- [TENT-clientwise dirichlet] weighted_before=33.49% weighted_after=56.80%
- [TENT-clientwise volume] weighted_before=34.35% weighted_after=48.86%
- [TENT-clientwise integrated] weighted_before=32.73% weighted_after=47.54%


## Tiny-ImageNet-C (fog s3) — 50 rounds (ResNet18), 5 clients

**Notes:** LE = local epochs.  
Non-IID settings: **C1 = Dirichlet (α=0.5)**, **C2 = Volume (100–2000)**, **C3 = Integrated (α=0.5 + 100–2000)**.

### FedSGD (LE=1)
- **IID:** Round 50 acc = **16.18%**
- **C1 (Dirichlet α=0.5):** Round 50 acc = **15.53%**
- **C2 (Volume 100–2000):** Round 50 acc = **3.33%**
- **C3 (Integrated):** Round 50 acc = **3.49%**

### FedAvg (LE=2)
- **IID:** Round 50 acc = **17.19%**
- **C1 (Dirichlet α=0.5):** Round 50 acc = **17.28%**
- **C2 (Volume 100–2000):** Round 50 acc = **5.94%**
- **C3 (Integrated):** Round 50 acc = **6.01%**

### FedProx (μ=0.01, LE=2)
- **IID:** Round 50 acc = **17.68%**
- **C1 (Dirichlet α=0.5):** Round 50 acc = **17.12%**
- **C2 (Volume 100–2000):** Round 50 acc = **5.85%**
- **C3 (Integrated):** Round 50 acc = **5.83%**
