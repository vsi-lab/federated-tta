# Non-IID Baseline Results (10 Rounds)

These results report final fog accuracy after 10 communication rounds under different non-IID settings.

---

## FedAvg (Local Epochs = 20)

- **Class Imbalance (Dirichlet, α = 0.5):** 81.11%
- **Data Volume Imbalance (100–2000 samples/client):** —  
- **Integrated Imbalance (Dirichlet + Volume):** —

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

**Notes:**
- 5 clients
- Per-round non-IID resampling (as required)
- CIFAR-10 training, CIFAR-10-C (fog) evaluation
- Pretrained ResNet-18 trained on CIFAR-10
