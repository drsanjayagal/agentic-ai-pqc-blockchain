"""
Regenerate Figures 1 and 2 for the FCS manuscript.

Fixes:
  - Figure 1: larger canvas, sharper typography, no placeholder-arrow clutter.
  - Figure 2: legend moved OUTSIDE the plot (below the axes) so it no longer
    overlaps histogram content.

Usage:
    python regenerate_key_figures.py

Requires:
    data/raw/agent_trust.csv
    data/raw/agent_profiles.csv

Outputs:
    Figures/fig01_architecture.png
    Figures/fig02_trust_evolution.png
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw"
OUT = ROOT / "Figures"
OUT.mkdir(exist_ok=True)

C = {
    "primary": "#1f4e79",
    "accent": "#c00000",
    "good": "#2e7d32",
    "warn": "#e67e22",
    "neutral": "#7f8c8d",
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
    "savefig.format": "png",
    "savefig.bbox": "tight",
})


def save(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path, format="png", dpi=300, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    print(f"  wrote {path}")


# =============================================================================
# Figure 1 — Research-programme architecture
# =============================================================================
def fig01_architecture():
    fig, ax = plt.subplots(figsize=(12, 7.2))
    ax.set_position([0.01, 0.01, 0.98, 0.96])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")

    layers = [
        (0.30, 5.55, 3.05, 1.15,
         "Layer 1\nData Foundations\n(8 synthetic datasets)", "#d6e4f0"),
        (3.60, 5.55, 3.05, 1.15,
         "Layer 2\nAgent Behaviour\n(8 categories, 13 attack families)",
         "#d6e4f0"),
        (6.90, 5.55, 2.85, 1.15,
         "Layer 3\nBlockchain + PQC\n(5 primitives, PBFT-like)", "#d6e4f0"),
        (0.30, 3.65, 4.55, 1.35,
         "Layer 4a  —  Trust dynamics\n(long horizon, stealth adversary)",
         "#d6f0e4"),
        (4.95, 3.65, 4.80, 1.35,
         "Layer 4b  —  Detection asymmetry\n(per-attack-family analysis)",
         "#d6f0e4"),
        (0.30, 1.80, 4.55, 1.35,
         "Layer 5a  —  Consensus resilience\n(Byzantine fraction sweep)",
         "#fce4e4"),
        (4.95, 1.80, 4.80, 1.35,
         "Layer 5b  —  Migration Pareto frontier\n(PQC vs classical trade-offs)",
         "#fce4e4"),
        (0.30, 0.25, 9.45, 1.20,
         "Layer 6  —  Explainability stability + Generalization across seeds\n"
         "(feature rankings, bootstrap CIs)", "#e8e8e8"),
    ]
    for (x, y, w, h, label, fc) in layers:
        rect = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.03",
            facecolor=fc, edgecolor="black", linewidth=1.4,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2, y + h / 2, label,
            ha="center", va="center", fontsize=10.5, weight="bold",
        )

    arrows = [
        # Layer 1 -> Layer 2/3
        ((1.83, 5.55), (1.83, 5.00)),
        ((5.13, 5.55), (5.13, 5.00)),
        ((8.33, 5.55), (8.33, 5.00)),
        # Layer 2/3 -> Layer 4a/4b
        ((1.50, 3.65), (1.50, 3.20)),
        ((4.20, 3.65), (4.20, 3.20)),
        ((6.00, 3.65), (6.00, 3.20)),
        ((8.60, 3.65), (8.60, 3.20)),
        # Layer 4a/4b -> Layer 5a/5b
        ((2.55, 1.80), (2.55, 1.45)),
        ((6.00, 1.80), (6.00, 1.45)),
        ((5.00, 2.75), (5.00, 1.45)),
    ]
    for (a, b) in arrows:
        ax.add_patch(FancyArrowPatch(
            a, b, arrowstyle="-|>", mutation_scale=16,
            linewidth=1.3, color="black",
        ))

    ax.text(
        5.0, 6.95,
        "Research Programme Architecture",
        ha="center", va="center", fontsize=13, weight="bold",
    )
    save(fig, "fig01_architecture")


# =============================================================================
# Figure 2 — Trust evolution (legend FIXED — outside the axes)
# =============================================================================
def fig02_trust_evolution():
    trust = pd.read_csv(DATA / "agent_trust.csv")
    prof = pd.read_csv(DATA / "agent_profiles.csv")
    merged = trust.merge(
        prof[["agent_id", "agent_category"]], on="agent_id", how="left"
    )

    cats = ["honest", "selfish", "resource_constrained",
            "untrusted_external", "compromised", "malicious",
            "byzantine", "colluding"]

    fig, ax = plt.subplots(figsize=(10.5, 5.0))

    bins = np.linspace(0, 1, 41)
    handles = []
    labels = []
    for i, cat in enumerate(cats):
        sub = merged[merged["agent_category"] == cat]
        if len(sub) == 0:
            continue
        h = ax.hist(
            sub["trust_new"], bins=bins, density=True,
            histtype="step", linewidth=1.7,
            color=C["family"][i], alpha=0.9,
        )
        handles.append(h[2][0])
        labels.append(f"{cat.replace('_', ' ')}  (n={len(sub):,})")

    ax.set_xlabel("Updated trust score $T_\\mathrm{new}$")
    ax.set_ylabel("Probability density")
    ax.set_title("Trust-dynamics distributions across agent categories")
    ax.set_xlim(0, 1)

    # Legend BELOW the axes, spanning the full figure width.
    # This eliminates the legend-on-curve overlap that occurred when
    # loc='upper left' was used inside the axes.
    fig.legend(
        handles, labels,
        loc="lower center",
        ncol=4,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.06),
        frameon=False,
        columnspacing=1.6,
        handlelength=2.4,
    )

    # Reserve room at the bottom for the legend.
    fig.subplots_adjust(bottom=0.28)
    save(fig, "fig02_trust_evolution")


if __name__ == "__main__":
    print("Regenerating Figure 1 and Figure 2...")
    fig01_architecture()
    fig02_trust_evolution()
    print("Done. Both PNGs are in", OUT.resolve())