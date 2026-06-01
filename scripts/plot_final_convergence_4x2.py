from pathlib import Path
import json
import math
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(exist_ok=True)

SCENARIOS = [
    ("IID", "iid"),
    ("Non-IID C1", "c1"),
    ("Non-IID C2", "c2"),
    ("Non-IID C3", "c3"),
]

METHODS = [
    "FedAvg",
    "FedSGD",
    "FedProx",
    "FedBN",
    "FedTTA",
    "SemiFDA",
    "FDKD",
    "FedPP-UDA",
]

CIFAR_PATHS = {
    "iid": {
        "FedAvg": [
            "exp_checkpoints/checkpoints_fedavg_le20/metrics.jsonl",
            "exp_checkpoints/checkpoints_fedavg/metrics.jsonl",
        ],
        "FedSGD": [
            "exp_checkpoints/checkpoints_fedsgd_le1_iid__eval-cifar10c-fog/metrics.jsonl",
        ],
        "FedProx": [
            "exp_checkpoints/checkpoints_fedprox_mu0.01_le20_iid/metrics.jsonl",
        ],
        "FedBN": [
            "exp_checkpoints/checkpoints_fedbn/metrics.jsonl",
        ],
        "FedTTA": [
            "exp_checkpoints/checkpoints_fedtta_le20_iid/metrics.jsonl",
            "exp_checkpoints/checkpoints_fedtta/metrics.jsonl",
        ],
        "SemiFDA": [
            "exp_checkpoints/checkpoints_semifda_cifar10c_iid/metrics.jsonl",
            "exp_checkpoints/checkpoints_semifda_cifar10c_iid_le1/metrics.jsonl",
            "exp_checkpoints/checkpoints_semifda_cifar10c_iid_r20_le2_lr5e4/metrics.jsonl",
        ],
        "FDKD": [
            "exp_checkpoints/checkpoints_fdkd_cifar10c_iid_le1/metrics.jsonl",
        ],
        "FedPP-UDA": [
            "exp_checkpoints/checkpoints_fedppuda_cifar10c_iid_le1_thr09/metrics.jsonl",
            "exp_checkpoints/checkpoints_fedppuda_cifar10c_iid_le2_thr08/metrics.jsonl",
        ],
    },
    "c1": {
        "FedAvg": ["exp_checkpoints/checkpoints_fedavg_le20_dirichlet_a0.5/metrics.jsonl"],
        "FedSGD": ["exp_checkpoints/checkpoints_fedsgd_le1_dirichlet_a0.5/metrics.jsonl"],
        "FedProx": ["exp_checkpoints/checkpoints_fedprox_mu0.01_le20_dirichlet_a0.5/metrics.jsonl"],
        "FedBN": ["exp_checkpoints/checkpoints_fedbn_dirichlet_a0.5/metrics.jsonl"],
        "FedTTA": ["exp_checkpoints/checkpoints_fedtta_le20_dirichlet_a0.5/metrics.jsonl"],
        "SemiFDA": ["exp_checkpoints/checkpoints_semifda_cifar10c_dirichlet_le1/metrics.jsonl"],
        "FDKD": ["exp_checkpoints/checkpoints_fdkd_cifar10c_dirichlet_le1/metrics.jsonl"],
        "FedPP-UDA": ["exp_checkpoints/checkpoints_fedppuda_cifar10c_dirichlet_le1_thr09/metrics.jsonl"],
    },
    "c2": {
        "FedAvg": ["exp_checkpoints/checkpoints_fedavg_le20_volume_v100-2000/metrics.jsonl"],
        "FedSGD": ["exp_checkpoints/checkpoints_fedsgd_le1_volume_v100-2000/metrics.jsonl"],
        "FedProx": ["exp_checkpoints/checkpoints_fedprox_mu0.01_le20_volume_v100-2000/metrics.jsonl"],
        "FedBN": ["exp_checkpoints/checkpoints_fedbn_volume_v100-2000/metrics.jsonl"],
        "FedTTA": ["exp_checkpoints/checkpoints_fedtta_le20_volume_v100-2000/metrics.jsonl"],
        "SemiFDA": ["exp_checkpoints/checkpoints_semifda_cifar10c_volume_le1/metrics.jsonl"],
        "FDKD": ["exp_checkpoints/checkpoints_fdkd_cifar10c_volume_le1/metrics.jsonl"],
        "FedPP-UDA": ["exp_checkpoints/checkpoints_fedppuda_cifar10c_volume_le1_thr09/metrics.jsonl"],
    },
    "c3": {
        "FedAvg": ["exp_checkpoints/checkpoints_fedavg_le20_integrated_a0.5_v100-2000/metrics.jsonl"],
        "FedSGD": ["exp_checkpoints/checkpoints_fedsgd_le1_integrated_a0.5_v100-2000/metrics.jsonl"],
        "FedProx": ["exp_checkpoints/checkpoints_fedprox_mu0.01_le20_integrated_a0.5_v100-2000/metrics.jsonl"],
        "FedBN": ["exp_checkpoints/checkpoints_fedbn_integrated_a0.5_v100-2000/metrics.jsonl"],
        "FedTTA": ["exp_checkpoints/checkpoints_fedtta_le20_integrated_a0.5_v100-2000/metrics.jsonl"],
        "SemiFDA": ["exp_checkpoints/checkpoints_semifda_cifar10c_integrated_le1/metrics.jsonl"],
        "FDKD": ["exp_checkpoints/checkpoints_fdkd_cifar10c_integrated_le1/metrics.jsonl"],
        "FedPP-UDA": ["exp_checkpoints/checkpoints_fedppuda_cifar10c_integrated_le1_thr09/metrics.jsonl"],
    },
}

IMAGENET_PATHS = {
    "iid": {
        "FedAvg": [
            "exp_checkpoints/checkpoints_fedavg_tiny_le2_iid_fog_s3/metrics.jsonl",
            "exp_checkpoints/checkpoints_fedavg_tiny_le20_iid_fog_s3/metrics.jsonl",
            "exp_checkpoints/checkpoints_fedavg_tiny_le1_iid_fog_s3/metrics.jsonl",
        ],
        "FedSGD": ["exp_checkpoints/checkpoints_fedsgd_tiny_le1_iid_fog_s3/metrics.jsonl"],
        "FedProx": ["exp_checkpoints/checkpoints_fedprox_tiny_mu0.01_le2_iid_fog_s3/metrics.jsonl"],
        "FedBN": ["exp_checkpoints/checkpoints_fedbn_imagenetc_rounds/metrics_fog_s3.jsonl"],
        "FedTTA": ["exp_checkpoints/checkpoints_fedtta_imagenetc/metrics_fog_s3.jsonl"],
        "SemiFDA": [
            "exp_checkpoints/checkpoints_semifda_imagenetc_iid_smoke10_fix2_ls3_lr5e5/metrics_fog_s3_iid.jsonl",
            "exp_checkpoints/checkpoints_semifda_imagenetc_iid_smoke10_fix2_ls3/metrics_fog_s3_iid.jsonl",
            "exp_checkpoints/checkpoints_semifda_imagenetc_iid_smoke5_fix2/metrics_fog_s3_iid.jsonl",
        ],
        "FDKD": [
            "exp_checkpoints/checkpoints_fdkd_imagenetc_iid/metrics_fog_s3_iid_fixed.jsonl",
            "exp_checkpoints/checkpoints_fdkd_imagenetc_iid/metrics_fog_s3_iid.jsonl",
        ],
        "FedPP-UDA": ["exp_checkpoints/checkpoints_fedppuda_imagenetc_iid/metrics_fog_s3_iid.jsonl"],
    },
    "c1": {
        "FedAvg": ["exp_checkpoints/checkpoints_fedavg_tiny_le2_dirichlet_a0.5_fog_s3/metrics.jsonl"],
        "FedSGD": ["exp_checkpoints/checkpoints_fedsgd_tiny_le1_dirichlet_a0.5_fog_s3/metrics.jsonl"],
        "FedProx": ["exp_checkpoints/checkpoints_fedprox_tiny_mu0.01_le2_dirichlet_a0.5_fog_s3/metrics.jsonl"],
        "FedBN": ["exp_checkpoints/checkpoints_fedbn_imagenetc_rounds/metrics_fog_s3_dirichlet_a0.5.jsonl"],
        "FedTTA": ["exp_checkpoints/checkpoints_fedtta_imagenetc/metrics_fog_s3_dirichlet_a0.5.jsonl"],
        "SemiFDA": ["exp_checkpoints/checkpoints_semifda_imagenetc_dirichlet/metrics_fog_s3_dirichlet_a0.5.jsonl"],
        "FDKD": ["exp_checkpoints/checkpoints_fdkd_imagenetc_dirichlet/metrics_fog_s3_dirichlet_a0.5.jsonl"],
        "FedPP-UDA": ["exp_checkpoints/checkpoints_fedppuda_imagenetc_dirichlet/metrics_fog_s3_dirichlet_a0.5.jsonl"],
    },
    "c2": {
        "FedAvg": ["exp_checkpoints/checkpoints_fedavg_tiny_le2_volume_v100-2000_fog_s3/metrics.jsonl"],
        "FedSGD": ["exp_checkpoints/checkpoints_fedsgd_tiny_le1_volume_v100-2000_fog_s3/metrics.jsonl"],
        "FedProx": ["exp_checkpoints/checkpoints_fedprox_tiny_mu0.01_le2_volume_v100-2000_fog_s3/metrics.jsonl"],
        "FedBN": ["exp_checkpoints/checkpoints_fedbn_imagenetc_rounds/metrics_fog_s3_volume_v100-2000.jsonl"],
        "FedTTA": ["exp_checkpoints/checkpoints_fedtta_imagenetc/metrics_fog_s3_volume_v100-2000.jsonl"],
        "SemiFDA": ["exp_checkpoints/checkpoints_semifda_imagenetc_volume/metrics_fog_s3_volume_v100-2000.jsonl"],
        "FDKD": ["exp_checkpoints/checkpoints_fdkd_imagenetc_volume/metrics_fog_s3_volume_v100-2000.jsonl"],
        "FedPP-UDA": ["exp_checkpoints/checkpoints_fedppuda_imagenetc_volume/metrics_fog_s3_volume_v100-2000.jsonl"],
    },
    "c3": {
        "FedAvg": ["exp_checkpoints/checkpoints_fedavg_tiny_le2_integrated_a0.5_v100-2000_fog_s3/metrics.jsonl"],
        "FedSGD": ["exp_checkpoints/checkpoints_fedsgd_tiny_le1_integrated_a0.5_v100-2000_fog_s3/metrics.jsonl"],
        "FedProx": ["exp_checkpoints/checkpoints_fedprox_tiny_mu0.01_le2_integrated_a0.5_v100-2000_fog_s3/metrics.jsonl"],
        "FedBN": ["exp_checkpoints/checkpoints_fedbn_imagenetc_rounds/metrics_fog_s3_integrated_a0.5_v100-2000.jsonl"],
        "FedTTA": ["exp_checkpoints/checkpoints_fedtta_imagenetc/metrics_fog_s3_integrated_a0.5_v100-2000.jsonl"],
        "SemiFDA": ["exp_checkpoints/checkpoints_semifda_imagenetc_integrated/metrics_fog_s3_integrated_a0.5_v100-2000.jsonl"],
        "FDKD": ["exp_checkpoints/checkpoints_fdkd_imagenetc_integrated/metrics_fog_s3_integrated_a0.5_v100-2000.jsonl"],
        "FedPP-UDA": ["exp_checkpoints/checkpoints_fedppuda_imagenetc_integrated/metrics_fog_s3_integrated_a0.5_v100-2000.jsonl"],
    },
}

def first_existing(paths):
    for rel in paths:
        p = REPO / rel
        if p.exists():
            return p
    return None

def load_rows(path: Path):
    text = path.read_text().strip()
    if not text:
        return []
    text = text.replace("\\n", "\n")
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows

def series_from_rows(rows):
    if not rows:
        return [], [], []
    xs, accs, losses = [], [], []

    for r in rows:
        if "round" not in r:
            continue
        x = r["round"]

        acc = None
        if "after_acc" in r:
            acc = r["after_acc"]
        elif "acc_after" in r:
            acc = r["acc_after"]
        elif "fog_acc_after" in r:
            acc = r["fog_acc_after"]
        elif "fog_acc" in r:
            acc = r["fog_acc"]
        elif "fog_acc_mean" in r:
            acc = r["fog_acc_mean"]
        elif "eval_acc" in r:
            acc = r["eval_acc"]
        elif "acc" in r:
            acc = r["acc"]

        loss = None
        if "after_loss" in r:
            loss = r["after_loss"]
        elif "loss_after" in r:
            loss = r["loss_after"]
        elif "fog_loss_after" in r:
            loss = r["fog_loss_after"]
        elif "fog_loss" in r:
            loss = r["fog_loss"]
        elif "fog_loss_mean" in r:
            loss = r["fog_loss_mean"]
        elif "eval_loss" in r:
            loss = r["eval_loss"]
        elif "avg_loss" in r:
            loss = r["avg_loss"]
        elif "avg_client_loss" in r:
            loss = r["avg_client_loss"]
        elif "loss" in r:
            loss = r["loss"]

        if acc is not None:
            xs.append(x)
            accs.append(acc)
            losses.append(loss if loss is not None else math.nan)

    return xs, accs, losses

def plot_dataset(name, path_map, out_stem):
    fig, axes = plt.subplots(4, 2, figsize=(15, 18), sharex=False)

    for row_idx, (row_title, scenario_key) in enumerate(SCENARIOS):
        for method in METHODS:
            p = first_existing(path_map[scenario_key][method])
            if p is None:
                print(f"[MISSING] {name} {scenario_key} {method}")
                continue
            rows = load_rows(p)
            xs, accs, losses = series_from_rows(rows)
            if not xs:
                print(f"[EMPTY/UNPARSEABLE] {name} {scenario_key} {method}: {p}")
                continue

            axes[row_idx, 0].plot(xs, accs, label=method, linewidth=1.8)

            # plot loss only if at least one finite value exists
            finite_losses = [v for v in losses if not math.isnan(v)]
            if finite_losses:
                axes[row_idx, 1].plot(xs, losses, label=method, linewidth=1.8)
            else:
                print(f"[NO LOSS AVAILABLE] {name} {scenario_key} {method}: {p}")

        axes[row_idx, 0].set_title(f"{row_title} - Accuracy")
        axes[row_idx, 1].set_title(f"{row_title} - Loss")
        axes[row_idx, 0].set_ylabel("Accuracy (%)")
        axes[row_idx, 1].set_ylabel("Loss")
        axes[row_idx, 0].grid(True, alpha=0.3)
        axes[row_idx, 1].grid(True, alpha=0.3)
        axes[row_idx, 0].set_xlabel("Global Round")
        axes[row_idx, 1].set_xlabel("Global Round")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"{name}: 8-Method Convergence Comparison", y=0.999, fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    png = FIG_DIR / f"{out_stem}.png"
    pdf = FIG_DIR / f"{out_stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {png}")
    print(f"[SAVED] {pdf}")

if __name__ == "__main__":
    plot_dataset("CIFAR-10-C (fog)", CIFAR_PATHS, "convergence_cifar10c_fog_4x2_8models")
    plot_dataset("ImageNet-C (fog)", IMAGENET_PATHS, "convergence_imagenetc_fog_4x2_8models")
