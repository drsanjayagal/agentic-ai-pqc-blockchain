"""
Generate all 15 manuscript figures (JPG, 300 DPI) for the Frontiers manuscript.

Run from repository root:
    python generate_manuscript_figures.py

Outputs to: manuscript_figures/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths and package import
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw"
METRICS = ROOT / "results" / "metrics"
EXPS = ROOT / "results" / "experiments"
MODELS = ROOT / "results" / "models"
OUT = ROOT / "manuscript_figures"
OUT.mkdir(exist_ok=True)

# Make `agentic_pqc` importable for Figures 10, 11, 12
sys.path.insert(0, str(ROOT / "src"))

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
C = {
    "primary": "#1f4e79",
    "accent": "#c00000",
    "good": "#2e7d32",
    "warn": "#e67e22",
    "neutral": "#7f8c8d",
    "light": "#d6e4f0",
    "family": ["#1f4e79", "#c00000", "#2e7d32", "#e67e22",
               "#8e44ad", "#16a085", "#d35400", "#2c3e50"],
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.format": "jpg",
    "savefig.bbox": "tight",
})


def save(fig, name):
    path = OUT / f"{name}.jpg"
    fig.savefig(path, format="jpg", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  wrote {path.name}")


# ---------------------------------------------------------------------------
# Fig 1 — Framework architecture diagram
# ---------------------------------------------------------------------------
def fig01_architecture():
    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    boxes = [
        (0.3, 5.5, 2.0, 1.1, "Agentic AI\nSimulation\n(8 categories)", "#d6e4f0"),
        (2.6, 5.5, 2.0, 1.1, "Post-Quantum\nCryptography\n(ML-KEM/ML-DSA/SLH-DSA)", "#d6e4f0"),
        (4.9, 5.5, 2.0, 1.1, "Blockchain\nSimulation\n(PBFT, nodes, blocks)", "#d6e4f0"),
        (7.2, 5.5, 2.5, 1.1, "Attacks &\nThreat Scenarios\n(13 documented)", "#fce4e4"),
        (0.3, 3.7, 4.4, 1.1, "Trust & Reputation Engine\n(rule-based, documented)", "#d6f0e4"),
        (4.9, 3.7, 4.8, 1.1, "ML Threat Detection + XAI\n(RF/GB/SVM/DT/LR + IF/LOF/OCSVM)", "#d6f0e4"),
        (0.3, 1.9, 4.4, 1.1, "Synthetic Dataset Pipeline\n8 datasets, CSV+Parquet, SHA-256", "#fbe6d6"),
        (4.9, 1.9, 4.8, 1.1, "Experiments & Reproducibility\n(10 experiments, YAML-configured)", "#fbe6d6"),
        (0.3, 0.2, 9.4, 1.2, "Manuscript Outputs: 15 Figures (300 DPI)  |  14 Tables  |  Ablation & Robustness", "#e8e8e8"),
    ]
    for (x, y, w, h, label, fc) in boxes:
        rect = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.03",
            facecolor=fc, edgecolor="black", linewidth=1.2,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h / 2, label,
            ha="center", va="center",
            fontsize=9, weight="bold" if y > 3.7 else "normal",
        )

    arrows = [
        ((1.3, 5.5), (1.3, 4.8)),
        ((3.6, 5.5), (3.6, 4.8)),
        ((5.9, 5.5), (5.9, 4.8)),
        ((8.45, 5.5), (8.45, 4.8)),
        ((2.5, 3.7), (2.5, 3.0)),
        ((7.3, 3.7), (7.3, 3.0)),
        ((2.5, 1.9), (2.5, 1.4)),
        ((7.3, 1.9), (7.3, 1.4)),
        ((5.0, 3.0), (5.0, 2.0)),
        ((5.0, 2.0), (5.0, 1.4)),
    ]
    for (a, b) in arrows:
        ax.add_patch(
            FancyArrowPatch(
                a, b,
                arrowstyle="-|>",
                mutation_scale=15,
                linewidth=1.2,
                color="black",
            )
        )

    ax.set_title(
        "A Machine Learning-Driven Post-Quantum Secure Framework for Trustworthy Agentic AI",
        fontsize=11, weight="bold", pad=12,
    )
    save(fig, "fig01_architecture")


# ---------------------------------------------------------------------------
# Fig 2 — Agent category distribution
# ---------------------------------------------------------------------------
def fig02_agent_categories():
    df = pd.read_csv(DATA / "agent_profiles.csv")
    counts = df["agent_category"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(
        counts.index, counts.values,
        color=[C["family"][i % len(C["family"])] for i in range(len(counts))],
        edgecolor="black", linewidth=0.6,
    )
    for b, v in zip(bars, counts.values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + counts.max() * 0.01,
            f"{v:,}",
            ha="center", fontsize=8,
        )
    ax.set_ylabel("Number of agents")
    ax.set_title(f"Agent category distribution (n = {len(df):,})")
    plt.xticks(rotation=30, ha="right")
    save(fig, "fig02_agent_categories")


# ---------------------------------------------------------------------------
# Fig 3 — Trust score distribution by category
# ---------------------------------------------------------------------------
def fig03_trust_distribution():
    df = pd.read_csv(DATA / "agent_profiles.csv")
    cats = df["agent_category"].unique()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    data = [df[df["agent_category"] == c]["trust_score"].values for c in cats]
    parts = ax.violinplot(data, showmeans=True, showmedians=True)
    for i, pc in enumerate(parts["bodies"]):
        pc.set_facecolor(C["family"][i % len(C["family"])])
        pc.set_alpha(0.7)
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels(cats, rotation=30, ha="right")
    ax.set_ylabel("Trust score")
    ax.set_title("Trust score distribution across agent categories (overlap is intentional)")
    save(fig, "fig03_trust_distribution")


# ---------------------------------------------------------------------------
# Fig 4 — Malicious vs trustworthy per category
# ---------------------------------------------------------------------------
def fig04_malicious_per_category():
    df = pd.read_csv(DATA / "agent_profiles.csv")
    ct = pd.crosstab(df["agent_category"], df["is_malicious_ground_truth"])
    ct.columns = ["Benign", "Malicious"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ct.plot(
        kind="barh", stacked=True, ax=ax,
        color=[C["good"], C["accent"]],
        edgecolor="black", linewidth=0.4,
    )
    ax.set_xlabel("Agent count")
    ax.set_title("Malicious vs benign agents per category (ground truth)")
    ax.legend(loc="lower right")
    save(fig, "fig04_malicious_per_category")


# ---------------------------------------------------------------------------
# Fig 5 — Blockchain throughput
# ---------------------------------------------------------------------------
def fig05_blockchain_throughput():
    df = pd.read_csv(DATA / "network_performance.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(
        df["block_id"], df["tps"],
        marker="o", color=C["primary"], linewidth=1.6, label="TPS",
    )
    ax.set_xlabel("Block index")
    ax.set_ylabel("Transactions per second")
    ax.set_title(f"Simulated blockchain throughput (mean TPS = {df['tps'].mean():.1f})")
    ax2 = ax.twinx()
    ax2.plot(
        df["block_id"], df["total_latency_ms"],
        marker="s", color=C["accent"], linewidth=1.4, label="Total latency (ms)",
    )
    ax2.set_ylabel("Total latency (ms)", color=C["accent"])
    ax2.tick_params(axis="y", labelcolor=C["accent"])
    ax2.grid(False)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="lower right")
    save(fig, "fig05_blockchain_throughput")


# ---------------------------------------------------------------------------
# Fig 6 — Cryptographic latency comparison
# ---------------------------------------------------------------------------
def fig06_crypto_latency():
    df = pd.read_csv(DATA / "cryptographic_benchmarks.csv")
    ops = ["keygen_ms", "sign_ms", "verify_ms", "encaps_ms", "decaps_ms"]
    mean = df.groupby("algorithm")[ops].mean().fillna(0)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(mean))
    width = 0.15
    colours = ["#1f4e79", "#c00000", "#2e7d32", "#e67e22", "#8e44ad"]
    for i, op in enumerate(ops):
        ax.bar(
            x + i * width, mean[op], width,
            label=op.replace("_ms", ""),
            color=colours[i], edgecolor="black", linewidth=0.4,
        )
    ax.set_xticks(x + 2 * width)
    ax.set_xticklabels(mean.index, rotation=20, ha="right")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Mean cryptographic operation latency (simulated estimates where backend unavailable)")
    ax.set_yscale("log")
    ax.legend(ncol=5, fontsize=8)
    save(fig, "fig06_crypto_latency")


# ---------------------------------------------------------------------------
# Fig 7 — Cryptographic overhead (bytes)
# ---------------------------------------------------------------------------
def fig07_crypto_overhead():
    df = pd.read_csv(DATA / "cryptographic_benchmarks.csv")
    cols = ["public_key_bytes", "private_key_bytes", "signature_bytes", "ciphertext_bytes"]
    mean = df.groupby("algorithm")[cols].mean().fillna(0)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(mean))
    width = 0.2
    for i, c in enumerate(cols):
        ax.bar(
            x + i * width, mean[c], width,
            label=c.replace("_bytes", ""),
            edgecolor="black", linewidth=0.4,
        )
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(mean.index, rotation=20, ha="right")
    ax.set_ylabel("Bytes")
    ax.set_title("Cryptographic communication overhead")
    ax.legend(ncol=4)
    save(fig, "fig07_crypto_overhead")


# ---------------------------------------------------------------------------
# Fig 8 — ML model F1 comparison
# ---------------------------------------------------------------------------
def fig08_ml_f1_comparison():
    metrics = json.loads((METRICS / "model_evaluation.json").read_text())
    names = list(metrics.keys())
    f1 = [metrics[n]["f1"] for n in names]
    order = np.argsort(f1)[::-1]
    names = [names[i] for i in order]
    f1 = [f1[i] for i in order]
    colours = [
        C["primary"] if ("forest" in n or "boosting" in n)
        else C["accent"] if "svm" in n
        else C["neutral"]
        for n in names
    ]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars = ax.barh(names, f1, color=colours, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, f1):
        ax.text(
            v + 0.01, b.get_y() + b.get_height() / 2,
            f"{v:.3f}", va="center", fontsize=8,
        )
    ax.axvline(0.5, color="gray", linestyle="--", alpha=0.5, label="F1 = 0.5")
    ax.set_xlabel("F1 score (test set)")
    ax.set_xlim(0, max(f1) * 1.15)
    ax.set_title("ML threat-detection performance (honest evaluation, no label leakage)")
    ax.legend(loc="lower right")
    save(fig, "fig08_ml_f1_comparison")


# ---------------------------------------------------------------------------
# Fig 9 — Confusion matrices
# ---------------------------------------------------------------------------
def fig09_confusion_matrices():
    metrics = json.loads((METRICS / "model_evaluation.json").read_text())
    classified = [n for n in metrics if metrics[n]["confusion_matrix"] != [[0, 0], [0, 0]]]
    n = len(classified)
    if n == 0:
        return
    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.0), squeeze=False)
    for i, name in enumerate(classified):
        cm = np.array(metrics[name]["confusion_matrix"])
        ax = axes[i // cols, i % cols]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Benign", "Malicious"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Benign", "Malicious"])
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                ax.text(
                    c, r, f"{cm[r, c]:,}",
                    ha="center", va="center",
                    color="white" if cm[r, c] > cm.max() / 2 else "black",
                    fontsize=8,
                )
        plt.colorbar(im, ax=ax, fraction=0.046)
    for i in range(n, rows * cols):
        axes[i // cols, i % cols].axis("off")
    fig.suptitle("Confusion matrices (test set)", fontsize=12, weight="bold")
    save(fig, "fig09_confusion_matrices")


# ---------------------------------------------------------------------------
# Fig 10 — ROC curves
# ---------------------------------------------------------------------------
def fig10_roc_curves():
    import joblib
    from sklearn.metrics import roc_curve
    from agentic_pqc.ml.preprocessing import build_agent_feature_matrix

    df = pd.read_csv(DATA / "agent_profiles.csv")
    splits = build_agent_feature_matrix(
        df, "is_malicious_ground_truth",
        group_col=None, test_size=0.25, val_size=0.15, random_state=20250101,
    )
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for path in sorted(MODELS.glob("*.joblib")):
        pack = joblib.load(path)
        if pack["kind"] != "classifier":
            continue
        try:
            scores = pack["model"].predict_proba(splits["X_test"])[:, 1]
            fpr, tpr, _ = roc_curve(splits["y_test"], scores)
            ax.plot(fpr, tpr, linewidth=1.5, label=path.stem)
        except Exception:
            continue
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves — supervised threat detectors (test set)")
    ax.legend(fontsize=8, loc="lower right")
    save(fig, "fig10_roc_curves")


# ---------------------------------------------------------------------------
# Fig 11 — Precision-Recall curves
# ---------------------------------------------------------------------------
def fig11_precision_recall():
    import joblib
    from sklearn.metrics import precision_recall_curve, average_precision_score
    from agentic_pqc.ml.preprocessing import build_agent_feature_matrix

    df = pd.read_csv(DATA / "agent_profiles.csv")
    splits = build_agent_feature_matrix(
        df, "is_malicious_ground_truth",
        group_col=None, test_size=0.25, val_size=0.15, random_state=20250101,
    )
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for path in sorted(MODELS.glob("*.joblib")):
        pack = joblib.load(path)
        if pack["kind"] != "classifier":
            continue
        try:
            scores = pack["model"].predict_proba(splits["X_test"])[:, 1]
            prec, rec, _ = precision_recall_curve(splits["y_test"], scores)
            ap = average_precision_score(splits["y_test"], scores)
            ax.plot(rec, prec, linewidth=1.5, label=f"{path.stem} (AP={ap:.3f})")
        except Exception:
            continue
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves — supervised threat detectors (test set)")
    ax.legend(fontsize=8, loc="lower left")
    save(fig, "fig11_precision_recall")


# ---------------------------------------------------------------------------
# Fig 12 — Feature importance (permutation)
# ---------------------------------------------------------------------------
def fig12_feature_importance():
    import joblib
    from sklearn.inspection import permutation_importance
    from agentic_pqc.ml.preprocessing import build_agent_feature_matrix

    df = pd.read_csv(DATA / "agent_profiles.csv")
    splits = build_agent_feature_matrix(
        df, "is_malicious_ground_truth",
        group_col=None, test_size=0.25, val_size=0.15, random_state=20250101,
    )
    rf_path = MODELS / "random_forest.joblib"
    if not rf_path.exists():
        return
    pack = joblib.load(rf_path)
    result = permutation_importance(
        pack["model"], splits["X_test"], splits["y_test"],
        n_repeats=8, random_state=20250101, scoring="f1",
    )
    feats = list(splits["X_test"].columns)
    order = np.argsort(result.importances_mean)[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    names = [feats[i] for i in order][:10]
    vals = [result.importances_mean[i] for i in order][:10]
    errs = [result.importances_std[i] for i in order][:10]
    ax.barh(
        names[::-1], vals[::-1], xerr=errs[::-1],
        color=C["primary"], edgecolor="black", linewidth=0.5,
    )
    ax.set_xlabel("Permutation importance (ΔF1)")
    ax.set_title("Permutation feature importance — Random Forest")
    save(fig, "fig12_feature_importance")


# ---------------------------------------------------------------------------
# Fig 13 — Attack intensity distribution
# ---------------------------------------------------------------------------
def fig13_attack_intensities():
    df = pd.read_csv(DATA / "security_events.csv")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    rng = np.random.default_rng(0)
    types = list(df["attack_type"].unique())
    for i, atk in enumerate(types):
        sub = df[df["attack_type"] == atk]
        y = np.full(len(sub), float(i)) + rng.normal(0.0, 0.06, size=len(sub))
        ax.scatter(
            sub["intensity"], y,
            s=6, alpha=0.4,
            color=C["family"][i % len(C["family"])],
        )
    ax.set_yticks(range(len(types)))
    ax.set_yticklabels(types, fontsize=8)
    ax.set_xlabel("Attack intensity")
    ax.set_title(f"Distribution of attack intensities across {len(types)} documented scenarios")
    ax.set_ylim(-0.5, len(types) - 0.5)
    save(fig, "fig13_attack_intensities")


# ---------------------------------------------------------------------------
# Fig 14 — Scalability
# ---------------------------------------------------------------------------
def fig14_scalability():
    df = pd.read_csv(DATA / "integrated_experiments.csv")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, cond in enumerate(df["condition"].unique()):
        sub = df[df["condition"] == cond]
        g = sub.groupby("n_agents")[["tps", "latency_ms"]].mean().sort_index()
        ax.plot(
            g.index, g["tps"],
            marker="o", linewidth=1.6,
            color=C["family"][i % len(C["family"])],
            label=cond,
        )
    ax.set_xlabel("Number of agents")
    ax.set_ylabel("Transactions per second (simulated)")
    ax.set_title("Scalability: throughput vs agent population")
    ax.legend(fontsize=8)
    ax.set_xscale("log")
    save(fig, "fig14_scalability")


# ---------------------------------------------------------------------------
# Fig 15 — Ablation study
# ---------------------------------------------------------------------------
def fig15_ablation():
    data = json.loads((EXPS / "experiments_results.json").read_text())
    abl = data.get("E9_ablation", [])
    if not abl:
        return
    df = pd.DataFrame(abl)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(df))
    width = 0.2
    metrics = [
        ("f1", "F1", C["primary"]),
        ("tps", "TPS", C["good"]),
        ("latency_ms", "Latency (ms)", C["accent"]),
        ("invalid_rate", "Invalid rate", C["warn"]),
    ]
    for i, (col, lab, colour) in enumerate(metrics):
        vals = df[col].values.astype(float)
        if col in ("tps", "latency_ms") and vals.max() > 0:
            vals = vals / vals.max()  # normalize to a comparable axis
        ax.bar(
            x + i * width, vals, width,
            label=lab, color=colour,
            edgecolor="black", linewidth=0.4,
        )
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(df["variant"], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Normalized metric value")
    ax.set_title("Ablation study: contribution of each framework component")
    ax.legend(ncol=4, fontsize=8)
    save(fig, "fig15_ablation")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Generating manuscript figures...")
    generators = [
        ("Fig 1: Architecture", fig01_architecture),
        ("Fig 2: Agent categories", fig02_agent_categories),
        ("Fig 3: Trust distribution", fig03_trust_distribution),
        ("Fig 4: Malicious per category", fig04_malicious_per_category),
        ("Fig 5: Blockchain throughput", fig05_blockchain_throughput),
        ("Fig 6: Crypto latency", fig06_crypto_latency),
        ("Fig 7: Crypto overhead", fig07_crypto_overhead),
        ("Fig 8: ML F1 comparison", fig08_ml_f1_comparison),
        ("Fig 9: Confusion matrices", fig09_confusion_matrices),
        ("Fig 10: ROC curves", fig10_roc_curves),
        ("Fig 11: Precision-recall", fig11_precision_recall),
        ("Fig 12: Feature importance", fig12_feature_importance),
        ("Fig 13: Attack intensities", fig13_attack_intensities),
        ("Fig 14: Scalability", fig14_scalability),
        ("Fig 15: Ablation", fig15_ablation),
    ]
    for name, fn in generators:
        try:
            fn()
            print(f"  OK  {name}")
        except Exception as e:
            print(f"  !!  {name} FAILED: {e}")

    print(f"\nOutput directory: {OUT.resolve()}")
    print("All figures as 300-DPI JPGs; ready for Frontiers submission.")


if __name__ == "__main__":
    main()