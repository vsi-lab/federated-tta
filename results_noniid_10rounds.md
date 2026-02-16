# Non-IID Baseline Results (10 Rounds)

These results report final fog accuracy after 10 communication rounds under different non-IID settings.

---

## FedAvg (Local Epochs = 20)

- **Class Imbalance (Dirichlet, α = 0.5):** 81.11%
- **Data Volume Imbalance (100–2000 samples/client):** 88.51%
- **Integrated Imbalance (Dirichlet + Volume):** 87.88%

---

## FedSGD (Local Epochs = 1)

- **Class Imbalance (Dirichlet, α = 0.5):** 88.38%
- **Data Volume Imbalance (100–2000 samples/client):** 88.35%
- **Integrated Imbalance (Dirichlet + Volume):** 26.85%

---

## FedBN (Local Epochs = 20)

- **Class Imbalance (Dirichlet, α = 0.5):** 77.94%
- **Data Volume Imbalance (100–2000 samples/client):** 74.27%
- **Integrated Imbalance (Dirichlet + Volume):** 72.36%

---

## FedProx (μ = 0.01, Local Epochs = 20)

- **Class Imbalance (Dirichlet, α = 0.5):** 81.15%
- **Data Volume Imbalance (100–2000 samples/client):** 79.15%
- **Integrated Imbalance (Dirichlet + Volume):** 77.81%

---

## FedTTA (LE=20) — after TTA accuracy
- **Class Imbalance (Dirichlet) (α=0.5):** 84.17%
- **Data Volume Imbalance (100–2000):** 82.06%
- **Integrated Imbalance (α=0.5, 100–2000):** 81.74%


---

# Non-IID Baseline Results (50 Rounds)

## FedSGD (Local Epochs = 1)

- **Class Imbalance (Dirichlet, α = 0.5):** 81.72%
- **Data Volume Imbalance (100–2000 samples/client):** 75.92%
- **Integrated Imbalance (Dirichlet + Volume):** 77.22%

---

## FedBN (Local Epochs = 20)

- **Class Imbalance (Dirichlet, α = 0.5):** 81.23%
- **Data Volume Imbalance (100–2000 samples/client):** 81.05%
- **Integrated Imbalance (Dirichlet + Volume):** 80.23%

---

## FedAvg (Local Epochs = 20)

- **Class Imbalance (Dirichlet, α = 0.5):** 83.48%
- **Data Volume Imbalance (100–2000 samples/client):** 80.77%
- **Integrated Imbalance (Dirichlet + Volume):** 81.45%

---

## FedProx (μ = 0.01, Local Epochs = 20)
- **Class Imbalance (Dirichlet, α = 0.5):** 82.95%
- **Data Volume Imbalance (100–2000 samples/client):** 80.76%
- **Integrated Imbalance (Dirichlet + Volume):** 81.46%

---

## FedTTA (Local Epochs = 20) — report **after TTA** accuracy
- **Class Imbalance (Dirichlet, α = 0.5):** 86.36%
- **Data Volume Imbalance (100–2000 samples/client):** 83.39%
- **Integrated Imbalance (Dirichlet + Volume):** 83.47%

------------

**Notes:**
- 5 clients
- Per-round non-IID resampling (as required)
- CIFAR-10 training, CIFAR-10-C (fog) evaluation
- Pretrained ResNet-18 trained on CIFAR-10

