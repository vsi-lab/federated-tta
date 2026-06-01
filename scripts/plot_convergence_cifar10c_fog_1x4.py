import json
from pathlib import Path

import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]

# ---- Edit here only if your folder names change ----
PANELS = [
    ("IID", {
        "FedAvg":  REPO/"exp_checkpoints/checkpoints_fedavg_le20/metrics.jsonl",
        "FedSGD":  REPO/"exp_checkpoints/checkpoints_fedsgd_le1_iid/metrics.jsonl",  # if missing, script will search fallback
        "FedProx": REPO/"exp_checkpoints/checkpoints_fedprox_mu0.01_le20_iid/metrics.jsonl",
        "FedBN":   REPO/"exp_checkpoints/checkpoints_fedbn/metrics.jsonl",
        "FedTTA":  REPO/"exp_checkpoints/checkpoints_fedtta/metrics.jsonl",
    }),
    ("Non-IID C1 (Dirichlet α=0.5)", {
        "FedAvg":  REPO/"exp_checkpoints/checkpoints_fedavg_le20_dirichlet_a0.5/metrics.jsonl",
        "FedSGD":  REPO/"exp_checkpoints/checkpoints_fedsgd_le1_dirichlet_a0.5/metrics.jsonl",
        "FedProx": REPO/"exp_checkpoints/checkpoints_fedprox_mu0.01_le20_dirichlet_a0.5/metrics.jsonl",
        "FedBN":   REPO/"exp_checkpoints/checkpoints_fedbn_dirichlet_a0.5/metrics.jsonl",
        "FedTTA":  REPO/"exp_checkpoints/checkpoints_fedtta_le20_dirichlet_a0.5/metrics.jsonl",
    }),
    ("Non-IID C2 (Volume 100–2000)", {
        "FedAvg":  REPO/"exp_checkpoints/checkpoints_fedavg_le20_volume_v100-2000/metrics.jsonl",
        "FedSGD":  REPO/"exp_checkpoints/checkpoints_fedsgd_le1_volume_v100-2000/metrics.jsonl",
        "FedProx": REPO/"exp_checkpoints/checkpoints_fedprox_mu0.01_le20_volume_v100-2000/metrics.jsonl",
        "FedBN":   REPO/"exp_checkpoints/checkpoints_fedbn_volume_v100-2000/metrics.jsonl",
        "FedTTA":  REPO/"exp_checkpoints/checkpoints_fedtta_le20_volume_v100-2000/metrics.jsonl",
    }),
    ("Non-IID C3 (Integrated)", {
        "FedAvg":  REPO/"exp_checkpoints/checkpoints_fedavg_le20_integrated_a0.5_v100-2000/metrics.jsonl",
        "FedSGD":  REPO/"exp_checkpoints/checkpoints_fedsgd_le1_integrated_a0.5_v100-2000/metrics.jsonl",
        "FedProx": REPO/"exp_checkpoints/checkpoints_fedprox_mu0.01_le20_integrated_a0.5_v100-2000/metrics.jsonl",
        "FedBN":   REPO/"exp_checkpoints/checkpoints_fedbn_integrated_a0.5_v100-2000/metrics.jsonl",
        "FedTTA":  REPO/"exp_checkpoints/checkpoints_fedtta_le20_integrated_a0.5_v100-2000/metrics.jsonl",
    }),
]

# Fallback search for FedSGD IID because some runs used slightly different folder naming.
FALLBACKS = {
    "FedSGD": [
        "exp_checkpoints/checkpoints_fedsgd_le1_iid/metrics.jsonl",
        "exp_checkpoints/checkpoints_fedsgd_le1_iid_/metrics.jsonl",
        "exp_checkpoints/checkpoints_fedsgd_le1_iid__*/metrics.jsonl",  # your repo has an imagenetc-eval variant; we will filter it out below
        "exp_checkpoints/checkpoints_fedsgd*/metrics.jsonl",
    ]
}

def read_jsonl(path: Path):
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def pick_acc_key(rows):
    # common keys across your scripts
    candidates = [
        "fog_acc",          # CIFAR baselines often use this
        "acc",              # tiny scripts use this
        "acc_after",        # imagenetc fedtta style
        "after",            # possible
        "accuracy",
    ]
    keys = set()
    for r in rows[:10]:
        keys |= set(r.keys())
    for k in candidates:
        if k in keys:
            return k
    # last resort: find any key that looks like accuracy
    for k in keys:
        if "acc" in k.lower():
            return k
    return None

def ensure_path(method, p: Path) -> Path | None:
    if p.exists():
        return p

    # handle FedSGD IID naming variations
    if method in FALLBACKS:
        for pat in FALLBACKS[method]:
            for cand in REPO.glob(pat):
                # avoid accidentally grabbing imagenetc eval folder if present
                if "eval-imagenetc" in str(cand):
                    continue
                if cand.exists():
                    return cand
    return None

def extract_curve(path: Path):
    rows = read_jsonl(path)
    acc_key = pick_acc_key(rows)
    if acc_key is None:
        raise RuntimeError(f"Could not find an accuracy key in {path}")

    xs, ys = [], []
    for r in rows:
        if "round" not in r:
            continue
        xs.append(int(r["round"]))
        ys.append(float(r[acc_key]))
    # sort by round
    xy = sorted(zip(xs, ys), key=lambda t: t[0])
    if not xy:
        raise RuntimeError(f"No (round, acc) pairs found in {path}")
    xs, ys = zip(*xy)
    return xs, ys, acc_key

def main():
    fig, axes = plt.subplots(1, 4, figsize=(20, 4), sharey=True)
    fig.suptitle("CIFAR-10-C (fog): Accuracy vs Global Round", fontsize=12)

    for ax, (title, methods) in zip(axes, PANELS):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Global round")
        ax.grid(True, alpha=0.25)

        for method, raw_path in methods.items():
            p = ensure_path(method, raw_path)
            if p is None:
                print(f"[WARN] Missing {method} metrics for panel '{title}': expected {raw_path}")
                continue

            xs, ys, k = extract_curve(p)
            ax.plot(xs, ys, label=method, linewidth=1.8)
        ax.set_xlim(left=1)

    axes[0].set_ylabel("Accuracy (%)")
    # single legend for the whole figure
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))

    out_png = REPO/"figures/convergence_cifar10c_fog_1x4.png"
    out_pdf = REPO/"figures/convergence_cifar10c_fog_1x4.pdf"
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])

    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print("[OK] Saved:", out_png)
    print("[OK] Saved:", out_pdf)

if __name__ == "__main__":
    main()
