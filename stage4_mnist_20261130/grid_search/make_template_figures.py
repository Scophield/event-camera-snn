"""Rebuild the user's three Tencent-Docs-style charts, with error bars.

Template (from the user's screenshots):
  title  : 不同阈值 (Vth) 对模型准确率的影响 (T=2)
  x      : categorical epoch=2 / epoch=4 / epoch=8 / epoch=16
  series : v_th = 0.1, 0.5, 1, 1.5, 2 (blue/orange/yellow/green/cyan)
  labels : mean value printed above each point
  legend : bottom, one row
  added  : +/- 1 std error bars, n = 10 at every point

Data: results/summary.csv (mean / std of the 10 per-run best accuracies).
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures", "template")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 11,
})

rows = list(csv.DictReader(open(os.path.join(OUT, "summary.csv"), encoding="utf-8")))
DATA = {(float(r["T"]), float(r["vth"]), int(r["epochs"])): (float(r["mean_acc"]), float(r["std_acc"]))
        for r in rows}

VTH_VALUES = [0.1, 0.5, 1.0, 1.5, 2.0]
EPOCHS = [2, 4, 8, 16]
COLORS = ["#4472C4", "#ED7D31", "#FFC000", "#70AD47", "#2EC7C9"]
LABELS = ["v_th=0.1", "v_th=0.5", "v_th=1", "v_th=1.5", "v_th=2"]

CANDIDATES = [
    (0, 5, "center", "bottom"), (0, -12, "center", "top"),
    (-7, 3, "right", "bottom"), (7, 3, "left", "bottom"),
    (-7, -10, "right", "top"), (7, -10, "left", "top"),
    (0, 18, "center", "bottom"), (0, -25, "center", "top"),
]


def place_labels(fig, ax, items, fontsize=8):
    """Greedy label placement: try candidate offsets, skip boxes already used."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for x, y, text in items:
        for dx, dy, ha, va in CANDIDATES:
            t = ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy),
                            ha=ha, va=va, fontsize=fontsize, color="#333333", zorder=5)
            bb = t.get_window_extent(renderer)
            if not any(bb.overlaps(other) for other in boxes):
                boxes.append(bb)
                break
            t.remove()
        else:
            t = ax.annotate(text, (x, y), textcoords="offset points", xytext=(0, 5),
                            ha="center", va="bottom", fontsize=fontsize, color="#333333", zorder=5)
            boxes.append(t.get_window_extent(renderer))


for T in (2.0, 4.0, 6.0):
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    x = np.arange(len(EPOCHS))
    label_items = []
    for v, color, label in zip(VTH_VALUES, COLORS, LABELS):
        mean = np.array([DATA[(T, v, e)][0] for e in EPOCHS])
        std = np.array([DATA[(T, v, e)][1] for e in EPOCHS])
        ax.errorbar(x, mean, yerr=std, color=color, marker="o", markersize=5.5,
                    linewidth=1.8, capsize=3.5, elinewidth=1.1, capthick=1.1,
                    label=label, zorder=3)
        for xi, yi, si in zip(x, mean, std):
            label_items.append((xi, yi + si, f"{yi:.2f}"))
    place_labels(fig, ax, sorted(label_items, key=lambda it: (it[0], -it[1])))

    ax.set_xticks(x)
    ax.set_xticklabels([f"epoch={e}" for e in EPOCHS], fontsize=12)
    ax.set_xlim(-0.35, len(EPOCHS) - 0.65)
    ax.set_ylim(0, 97)
    ax.set_yticks(range(0, 91, 10))
    ax.set_yticklabels([str(i) for i in range(0, 91, 10)], fontsize=11)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, colors="#555555")
    ax.tick_params(axis="x", length=0, colors="#555555", pad=8)
    ax.set_title(f"不同阈值 (Vth) 对模型准确率的影响 (T={int(T)})", fontsize=16, pad=14)
    ax.text(0.012, 0.985, "误差棒：±1 标准差（n=10 次）", transform=ax.transAxes,
            va="top", ha="left", fontsize=9, color="#888888")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=5,
              frameon=False, fontsize=10, handlelength=1.8, columnspacing=1.2)
    fig.tight_layout()
    stem = f"fig_vth_effect_T{int(T)}_errorbar"
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{stem}.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote", stem)

print("dir:", FIG)
