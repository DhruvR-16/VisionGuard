#!/usr/bin/env python3
"""Draw docs/results.png from results/test.json (needs matplotlib)."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e2e2e0", "#ffffff"
COLORS = {"VisionGuard": "#257de0", "Structured VQA only": "#f47230", "Specialists only": "#00b894"}
OTHER = "#a9a9a6"

results = json.loads((ROOT / "results" / "test.json").read_text())
methods = results["methods"]
plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID})
fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.9), width_ratios=[1.15, 1], facecolor=SURFACE)

for i, (name, m) in enumerate(methods.items()):
    color = COLORS.get(name, OTHER)
    left.plot(m["accuracy_ci"], [i, i], color=color, lw=2, solid_capstyle="round")
    left.plot(m["accuracy"], i, "o", color=color, ms=9, mec=SURFACE, mew=2)
    left.text(1.005, i, f"{m['accuracy']:.1%}", va="center", color=INK, transform=left.get_yaxis_transform())
left.set_yticks(range(len(methods)), methods, color=INK)
left.invert_yaxis()
left.set_xlim(0.4, 1)
left.axvline(0.5, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=0)
left.text(0.51, 4, "guessing: 50%", color=MUTED, fontsize=9, va="center")
left.set_title("Accuracy with 95% interval", loc="left", color=INK, fontsize=11, pad=14)

for name, color in COLORS.items():
    curve = [c for c in results["risk_coverage"][name] if c["coverage"] >= 0.2]
    right.plot([c["coverage"] for c in curve], [c["accuracy"] for c in curve], color=color, lw=2, label=name)
right.legend(frameon=False, loc="lower left", labelcolor=INK)
right.set_ylim(0.7, 1.005)
right.set_xlabel("share of claims answered, most confident first")
right.set_title("Accuracy when allowed to abstain", loc="left", color=INK, fontsize=11, pad=14)
right.yaxis.grid(True, color=GRID, lw=1)

left.xaxis.grid(True, color=GRID, lw=1)
for axis in (left.xaxis, right.xaxis, right.yaxis):
    axis.set_major_formatter(lambda v, _: f"{v:.0%}")
for ax in (left, right):
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
fig.tight_layout(w_pad=4)
(ROOT / "docs").mkdir(exist_ok=True)
fig.savefig(ROOT / "docs" / "results.png", dpi=160, facecolor=SURFACE)
