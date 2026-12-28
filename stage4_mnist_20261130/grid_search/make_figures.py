"""Publication-style error-bar figures from results/summary.csv.

Figures
  fig1_acc_vs_vth.png/.pdf   : accuracy vs vth, series = T, panels = epoch 8 / 16
  fig2_acc_vs_epoch.png/.pdf : accuracy vs epoch, series = vth, panels = T 2 / 4 / 6

Error bars: +/- 1 std (or sem with --err sem), n = 10 runs per point.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--err", choices=["std", "sem"], default="std")
args = ap.parse_args()
ERR_COL = "std_acc" if args.err == "std" else "sem_acc"
ERR_LABEL = r"$\pm 1\,$std (n=10)" if args.err == "std" else r"$\pm 1\,$SEM (n=10)"

rows = list(csv.DictReader(open(os.path.join(OUT, "summary.csv"), encoding="utf-8")))
DATA = {(float(r["T"]), float(r["vth"]), int(r["epochs"])):
        (float(r["mean_acc"]), float(r[ERR_COL])) for r in rows}

T_VALUES = [2.0, 4.0, 6.0]
VTH_VALUES = [0.1, 0.5, 1.0, 1.5, 2.0]
EPOCHS = [2, 4, 8, 16]
T_COLORS = {2.0: "#0072B2", 4.0: "#D55E00", 6.0: "#009E73"}
T_MARKERS = {2.0: "o", 4.0: "s", 6.0: "^"}
VTH_COLORS = {0.1: "#0072B2", 0.5: "#E69F00", 1.0: "#009E73", 1.5: "#CC79A7", 2.0: "#999999"}
VTH_MARKERS = {0.1: "o", 0.5: "s", 1.0: "^", 1.5: "D", 2.0: "v"}

plt.rcParams.update({
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.bbox": "tight",
})


def style_axes(ax, ylabel=True):
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    if ylabel:
        ax.set_ylabel("Test accuracy (%)")


def vth_plot(ax, epoch, show_legend=False, title=None):
    x = np.arange(len(VTH_VALUES))
    for T in T_VALUES:
        means = [DATA[(T, v, epoch)][0] for v in VTH_VALUES]
        errs = [DATA[(T, v, epoch)][1] for v in VTH_VALUES]
        ax.errorbar(x, means, yerr=errs, color=T_COLORS[T], marker=T_MARKERS[T],
                    markersize=6, linewidth=1.6, capsize=4, elinewidth=1.3,
                    capthick=1.2, label=f"T={int(T)}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in VTH_VALUES])
    ax.set_xlabel(r"Threshold $v_{th}$")
    style_axes(ax)
    if title:
        ax.set_title(title)
    if show_legend:
        ax.legend(loc="lower left", fontsize=9)


def epoch_plot(ax, T, show_legend=False, title=None):
    x = np.arange(len(EPOCHS))
    for v in VTH_VALUES:
        means = [DATA[(T, v, e)][0] for e in EPOCHS]
        errs = [DATA[(T, v, e)][1] for e in EPOCHS]
        ax.errorbar(x, means, yerr=errs, color=VTH_COLORS[v], marker=VTH_MARKERS[v],
                    markersize=6, linewidth=1.6, capsize=4, elinewidth=1.3,
                    capthick=1.2, label=f"vth={v:g}")
    ax.set_xticks(x)
    ax.set_xticklabels([str(e) for e in EPOCHS])
    ax.set_xlabel("Epochs")
    style_axes(ax)
    if title:
        ax.set_title(title)
    if show_legend:
        ax.legend(loc="lower left", fontsize=8, ncol=2)


# ---------- Figure 1: accuracy vs vth, two epochs
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
vth_plot(axes[0], 8, show_legend=True, title="(a) epoch = 8")
vth_plot(axes[1], 16, title="(b) epoch = 16")
fig.suptitle(f"Stage4 binary SNN: test accuracy vs. threshold ({ERR_LABEL})", y=1.02)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"fig1_acc_vs_vth.{ext}"), dpi=300)
plt.close(fig)

# ---------- Figure 2: accuracy vs epochs, one panel per T
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
for ax, T in zip(axes, T_VALUES):
    epoch_plot(ax, T, title=f"T={int(T)}")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9,
           bbox_to_anchor=(0.5, -0.02))
fig.suptitle(f"Stage4 binary SNN: test accuracy vs. epochs ({ERR_LABEL})", y=1.02)
fig.tight_layout(rect=(0, 0.08, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"fig2_acc_vs_epoch.{ext}"), dpi=300)
plt.close(fig)

print("wrote:")
for n in sorted(os.listdir(FIG)):
    print(" ", n)
