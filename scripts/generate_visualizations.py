"""Generate publication-quality figures from experiment outputs.

Usage:
    python scripts/generate_visualizations.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_pqc.config import get_path, load_config  # noqa: E402
from agentic_pqc.utils.logging import get_logger  # noqa: E402


def _save(fig, base: Path, name: str) -> None:
    base.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(base / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    cfg = load_config(["default", "experiments"])
    log = get_logger("generate_visualizations", get_path(cfg, "results_logs") / "generate_visualizations.log")
    raw = get_path(cfg, "data_raw")
    exp_dir = get_path(cfg, "results_experiments")
    viz = get_path(cfg, "visualizations")
    n_written = 0

    # Figure 1 — agent category distribution
    try:
        df = pd.read_csv(raw / "agent_profiles.csv")
        fig, ax = plt.subplots(figsize=(9, 4.5))
        df["agent_category"].value_counts().plot(kind="bar", ax=ax, color="#4C72B0")
        ax.set_title("Agent category distribution")
        ax.set_ylabel("Count")
        _save(fig, viz / "distributions", "fig01_agent_category_distribution")
        n_written += 1
    except Exception as e:
        log.warning("Fig1 skipped: %s", e)

    # Figure 2 — trust score distribution
    try:
        df = pd.read_csv(raw / "agent_profiles.csv")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hist(df["trust_score"], bins=40, color="#55A868", alpha=0.8)
        ax.set_title("Trust score distribution")
        ax.set_xlabel("Trust score"); ax.set_ylabel("Count")
        _save(fig, viz / "distributions", "fig02_trust_score_distribution")
        n_written += 1
    except Exception as e:
        log.warning("Fig2 skipped: %s", e)

    # Figure 3 — malicious vs trustworthy
    try:
        df = pd.read_csv(raw / "agent_profiles.csv")
        fig, ax = plt.subplots(figsize=(7, 4.5))
        df["is_malicious_ground_truth"].map({0: "trustworthy", 1: "malicious"}).value_counts().plot(kind="bar", ax=ax, color=["#55A868", "#C44E52"])
        ax.set_title("Malicious vs trustworthy agents")
        ax.set_ylabel("Count")
        _save(fig, viz / "security", "fig03_malicious_vs_trustworthy")
        n_written += 1
    except Exception as e:
        log.warning("Fig3 skipped: %s", e)

    # Figure 4 — blockchain transaction performance
    try:
        df = pd.read_csv(raw / "network_performance.csv")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(df["block_id"], df["tps"], marker="o")
        ax.set_title("Blockchain throughput (simulated)")
        ax.set_xlabel("Block ID"); ax.set_ylabel("Transactions per second")
        _save(fig, viz / "performance", "fig04_blockchain_tps")
        n_written += 1
    except Exception as e:
        log.warning("Fig4 skipped: %s", e)

    # Figure 5 — crypto latency comparison
    try:
        df = pd.read_csv(raw / "cryptographic_benchmarks.csv")
        lat = df.groupby("algorithm")[["keygen_ms", "sign_ms", "verify_ms", "encaps_ms", "decaps_ms"]].mean()
        fig, ax = plt.subplots(figsize=(10, 5))
        lat.plot(kind="bar", ax=ax)
        ax.set_title("Cryptographic latency (mean per operation; simulated if is_simulated)")
        ax.set_ylabel("Latency (ms)")
        _save(fig, viz / "performance", "fig05_crypto_latency")
        n_written += 1
    except Exception as e:
        log.warning("Fig5 skipped: %s", e)

    # Figure 6 — crypto communication overhead
    try:
        df = pd.read_csv(raw / "cryptographic_benchmarks.csv")
        size = df.groupby("algorithm")[["public_key_bytes", "private_key_bytes", "signature_bytes", "ciphertext_bytes"]].mean()
        fig, ax = plt.subplots(figsize=(10, 5))
        size.plot(kind="bar", ax=ax)
        ax.set_title("Cryptographic communication overhead (bytes)")
        ax.set_ylabel("Bytes")
        _save(fig, viz / "performance", "fig06_crypto_overhead")
        n_written += 1
    except Exception as e:
        log.warning("Fig6 skipped: %s", e)

    # Figure 7 — ML model performance comparison
    try:
        metrics = json.loads((get_path(cfg, "results_metrics") / "model_evaluation.json").read_text())
        if metrics:
            names = list(metrics.keys())
            f1 = [metrics[n]["f1"] for n in names]
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.bar(names, f1, color="#4C72B0")
            ax.set_title("ML model comparison (F1 on test set)")
            ax.set_ylabel("F1"); ax.set_ylim(0, 1)
            _save(fig, viz / "performance", "fig07_ml_model_comparison")
            n_written += 1
    except Exception as e:
        log.warning("Fig7 skipped: %s", e)

    # Figure 8 — confusion matrices
    try:
        metrics = json.loads((get_path(cfg, "results_metrics") / "model_evaluation.json").read_text())
        names = [n for n in metrics if metrics[n].get("confusion_matrix")]
        if names:
            n = len(names)
            fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), squeeze=False)
            for i, name in enumerate(names):
                cm = np.array(metrics[name]["confusion_matrix"])
                axes[0, i].imshow(cm, cmap="Blues")
                axes[0, i].set_title(name)
                for r in range(cm.shape[0]):
                    for c in range(cm.shape[1]):
                        axes[0, i].text(c, r, str(cm[r, c]), ha="center", va="center")
            fig.suptitle("Confusion matrices (test set)")
            _save(fig, viz / "performance", "fig08_confusion_matrices")
            n_written += 1
    except Exception as e:
        log.warning("Fig8 skipped: %s", e)

        # Figure 13 — attack detection by intensity
        try:
            df = pd.read_csv(raw / "security_events.csv")
            fig, ax = plt.subplots(figsize=(9, 5))
            rng = np.random.default_rng(0)
            attack_types = list(df["attack_type"].unique())
            for i, atk in enumerate(attack_types):
                sub = df[df["attack_type"] == atk]
                # y-position: horizontal strip for this attack type, jittered
                y = np.full(len(sub), float(i)) + rng.normal(0.0, 0.06, size=len(sub))
                ax.scatter(sub["intensity"], y, s=6, alpha=0.45, label=atk)
            ax.set_title("Attack intensities by type (synthetic)")
            ax.set_xlabel("Intensity")
            ax.set_yticks(range(len(attack_types)))
            ax.set_yticklabels(attack_types, fontsize=8)
            ax.set_ylim(-0.5, len(attack_types) - 0.5)
            ax.grid(True, alpha=0.3)
            _save(fig, viz / "security", "fig13_attack_intensities")
            n_written += 1
        except Exception as e:
            log.warning("Fig13 skipped: %s", e)

    # Figure 14 — scalability (from integrated experiments)
    try:
        df = pd.read_csv(raw / "integrated_experiments.csv")
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for cond in df["condition"].unique():
            sub = df[df["condition"] == cond]
            g = sub.groupby("n_agents")["tps"].mean().sort_index()
            ax.plot(g.index, g.values, marker="o", label=cond)
        ax.set_title("Scalability: TPS vs agent population")
        ax.set_xlabel("Number of agents"); ax.set_ylabel("TPS (simulated)")
        ax.legend(fontsize=7)
        _save(fig, viz / "scalability", "fig14_scalability_tps")
        n_written += 1
    except Exception as e:
        log.warning("Fig14 skipped: %s", e)

    # Figure 15 — ablation
    try:
        abl = json.loads((exp_dir / "experiments_results.json").read_text()).get("E9_ablation")
        if abl:
            df = pd.DataFrame(abl)
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.bar(df["variant"], df["f1"], color="#4C72B0")
            ax.set_title("Ablation study (F1)")
            ax.set_ylim(0, 1)
            plt.xticks(rotation=30, ha="right")
            _save(fig, viz / "performance", "fig15_ablation_f1")
            n_written += 1
    except Exception as e:
        log.warning("Fig15 skipped: %s", e)

    # Figure 16 — integrated framework performance
    try:
        df = pd.read_csv(raw / "integrated_experiments.csv")
        fig, ax = plt.subplots(figsize=(9, 4.5))
        df.groupby("condition")[["tps", "latency_ms", "detection_f1"]].mean().plot(kind="bar", ax=ax)
        ax.set_title("Integrated framework: aggregate performance")
        _save(fig, viz / "performance", "fig16_integrated_performance")
        n_written += 1
    except Exception as e:
        log.warning("Fig16 skipped: %s", e)

    log.info("Wrote %d figures.", n_written)
    print(f"OK — {n_written} figures written under", viz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())