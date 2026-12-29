# generate_architecture_figure.py
# Requires: matplotlib
# Output: figure/fig01_architecture.jpg

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

os.makedirs("figure", exist_ok=True)

fig, ax = plt.subplots(figsize=(12, 6.8))
ax.set_xlim(0, 12)
ax.set_ylim(0, 7)
ax.axis("off")

def box(x, y, w, h, title, subtitle="", fc="#eef3fb", ec="#2f4b7c"):
    patch = FancyBboxPatch((x, y), w, h,
                           boxstyle="round,pad=0.04,rounding_size=0.12",
                           linewidth=1.2, edgecolor=ec, facecolor=fc)
    ax.add_patch(patch)
    ax.text(x + w/2, y + h*0.62, title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1f2d3d")
    if subtitle:
        ax.text(x + w/2, y + h*0.28, subtitle, ha="center", va="center",
                fontsize=8.2, color="#3b4a5a")

def arrow(x1, y1, x2, y2, style="-|>", lw=1.2, color="#4a5a6a"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle=style, mutation_scale=12,
                                 linewidth=lw, color=color))

# Top row: inputs and executable components
box(0.4, 5.1, 2.2, 1.15, "Agent population\nsimulator", "8 categories; 20,000 agents", fc="#e8f1ff")
box(3.0, 5.1, 2.2, 1.15, "Attack scenario\ngenerator", "13 scenarios; intensity levels", fc="#e8f1ff")
box(5.6, 5.1, 2.2, 1.15, "Post-quantum\nbenchmark module", "ML-KEM / ML-DSA / SLH-DSA\nvs RSA / ECDSA", fc="#e9f7ef", ec="#2e7d32")
box(8.2, 5.1, 2.2, 1.15, "Trust and reputation\nengine", "Rule-based update;\nadmission-aware trust", fc="#fff4e5", ec="#b26a00")

# Middle row: data and processing
box(0.4, 3.0, 2.2, 1.15, "Behaviour and\ntransaction logs", "agent_behaviour; blockchain_transactions", fc="#f5f7fa")
box(3.0, 3.0, 2.2, 1.15, "PBFT-like blockchain\nsimulator", "n=20; Byzantine threshold;\nvalidator admission", fc="#e8f1ff")
box(5.6, 3.0, 2.2, 1.15, "Feature construction", "8 behaviour-only observables;\nleakage guard", fc="#f5f7fa")
box(8.2, 3.0, 2.2, 1.15, "ML detection pipeline", "5 supervised + 3 anomaly\ndetectors", fc="#e9f7ef", ec="#2e7d32")

# Bottom row: outputs
box(1.6, 0.75, 2.6, 1.05, "Detection metrics", "F1, ROC-AUC, PR-AUC,\nconfusion matrices", fc="#f5f7fa")
box(4.7, 0.75, 2.6, 1.05, "Blockchain metrics", "TPS, latency,\ninvalid-transaction rate", fc="#f5f7fa")
box(7.8, 0.75, 2.6, 1.05, "Reproducibility artifacts", "JSON manifests, SHA-256 checksums,\nfigures and tables", fc="#f5f7fa")

# Arrows: top to middle
arrow(1.5, 5.1, 1.5, 4.15)
arrow(4.1, 5.1, 4.1, 4.15)
arrow(6.7, 5.1, 6.7, 4.15)
arrow(9.3, 5.1, 9.3, 4.15)

# Arrows: middle flow
arrow(2.6, 3.58, 3.0, 3.58)
arrow(5.2, 3.58, 5.6, 3.58)
arrow(7.8, 3.58, 8.2, 3.58)

# Arrows: middle to bottom
arrow(2.9, 3.0, 2.9, 1.8)
arrow(6.0, 3.0, 6.0, 1.8)
arrow(9.1, 3.0, 9.1, 1.8)

# Legend-style annotations
ax.text(0.4, 6.65, "Simulated components", fontsize=9, color="#2f4b7c",
        bbox=dict(boxstyle="round,pad=0.25", fc="#e8f1ff", ec="#2f4b7c", lw=0.8))
ax.text(4.3, 6.65, "Executable components", fontsize=9, color="#2e7d32",
        bbox=dict(boxstyle="round,pad=0.25", fc="#e9f7ef", ec="#2e7d32", lw=0.8))
ax.text(8.2, 6.65, "Data / output", fontsize=9, color="#3b4a5a",
        bbox=dict(boxstyle="round,pad=0.25", fc="#f5f7fa", ec="#3b4a5a", lw=0.8))

plt.tight_layout()
out = "figure/fig01_architecture.jpg"
plt.savefig(out, dpi=300, format="jpg", bbox_inches="tight")
plt.close(fig)
print(f"Wrote {out}")