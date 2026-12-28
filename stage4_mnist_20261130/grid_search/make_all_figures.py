"""Error-bar figures for every one of the 60 configurations.

per_config/acc_T{t}_vth{v}_epoch{e}.png|pdf
    accuracy vs epoch for that configuration: mean +/- 1 std over the 10 runs,
    individual runs drawn as faint grey lines, plus the per-run-best mean +/- std.

fig3_acc_vs_vth_all_epochs.png|pdf
    accuracy vs vth, series = T, one panel per epoch (2 / 4 / 8 / 16).

fig4_best_acc_bars.png|pdf
    mean of the 10 per-run best test accuracies, grouped by vth and epoch,
    one panel per T, with std error bars (this is the metric in summary.csv).
"""
import collections
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
PER = os.path.join(FIG, "per_config")
os.makedirs(PER, exist_ok=True)

T_VALUES = [2.0, 4.0, 6.0]
VTH_VALUES = [0.1, 0.5, 1.0, 1.5, 2.0]
EPOCHS = [2, 4, 8, 16]
T_COLORS = {2.0: "#0072B2", 4.0: "#D55E00", 6.0: "#009E73"}
T_MARKERS = {2.0: "o", 4.0: "s", 6.0: "^"}
EP_COLORS = {2: "#56B4E9", 4: "#009E73", 8: "#E69F00", 16: "#CC79A7"}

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

# ---- per-epoch accuracy of every run
epoch_acc = collections.defaultdict(lambda: collections.defaultdict(dict))
with open(os.path.join(OUT, "epoch_acc.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        key = (float(r["T"]), float(r["vth"]), int(r["epochs"]))
        epoch_acc[key][int(r["epoch"])][int(r["run"])] = float(r["test_acc"])

# ---- per-run best metric (summary)
best = {}
with open(os.path.join(OUT, "summary.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        best[(float(r["T"]), float(r["vth"]), int(r["epochs"]))] = (
            float(r["mean_acc"]), float(r["std_acc"]))


def per_config(T, vth, E):
    d = epoch_acc[(T, vth, E)]
    eps = sorted(d)
    means = [np.mean(list(d[e].values())) for e in eps]
    stds = [np.std(list(d[e].values()), ddof=1) for e in eps]
    bm, bs = best[(T, vth, E)]

    fig, ax = plt.subplots(figsize=(5.4, 4.0))
    for run in range(1, 11):
        ax.plot(eps, [d[e][run] for e in eps], color="#b0b0b0", lw=0.8, alpha=0.6,
                zorder=1, label="individual runs" if run == 1 else None)
    ax.errorbar(eps, means, yerr=stds, color=T_COLORS[T], marker=T_MARKERS[T],
                markersize=6, linewidth=1.8, capsize=4, elinewidth=1.3,
                capthick=1.2, zorder=3, label="mean ± 1 std (n=10)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(eps)
    ax.set_title(f"T={int(T)}, vth={vth:g}, epoch={E}\n"
                 f"per-run best: {bm:.2f} ± {bs:.2f}% (n=10)", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2,
              fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(PER, f"acc_T{int(T)}_vth{vth:.1f}_epoch{E}.{ext}"), dpi=300)
    plt.close(fig)


for T in T_VALUES:
    for vth in VTH_VALUES:
        for E in EPOCHS:
            per_config(T, vth, E)

# ---- fig3: accuracy vs vth, one panel per epoch
fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), sharey=True)
for ax, E in zip(axes.flat, EPOCHS):
    x = np.arange(len(VTH_VALUES))
    for T in T_VALUES:
        means = [best[(T, v, E)][0] for v in VTH_VALUES]
        stds = [best[(T, v, E)][1] for v in VTH_VALUES]
        ax.errorbar(x, means, yerr=stds, color=T_COLORS[T], marker=T_MARKERS[T],
                    markersize=6, linewidth=1.6, capsize=4, elinewidth=1.3,
                    capthick=1.2, label=f"T={int(T)}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in VTH_VALUES])
    ax.set_xlabel(r"Threshold $v_{th}$")
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_title(f"epoch = {E}")
    ax.grid(True)
axes[0, 0].set_ylabel("Test accuracy (%)")
axes[1, 0].set_ylabel("Test accuracy (%)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Stage4 binary SNN: per-run best test accuracy vs. threshold "
             r"($\pm 1\,$std, n=10)", y=1.01)
fig.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"fig3_acc_vs_vth.{ext}"), dpi=300)
plt.close(fig)

# ---- fig4: grouped bars, mean of per-run best, one panel per T
fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), sharey=True)
width = 0.19
x = np.arange(len(VTH_VALUES))
for ax, T in zip(axes, T_VALUES):
    for k, E in enumerate(EPOCHS):
        means = [best[(T, v, E)][0] for v in VTH_VALUES]
        stds = [best[(T, v, E)][1] for v in VTH_VALUES]
        ax.bar(x + (k - 1.5) * width, means, width, yerr=stds, capsize=3,
               color=EP_COLORS[E], alpha=0.9, edgecolor="white", linewidth=0.5,
               label=f"epoch={E}", error_kw=dict(elinewidth=1.0, capthick=1.0))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in VTH_VALUES])
    ax.set_xlabel(r"Threshold $v_{th}$")
    ax.set_title(f"T={int(T)}")
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y")
    if T == 2.0:
        ax.set_ylabel("Best test accuracy (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, -0.04), fontsize=9)
fig.suptitle("Stage4 binary SNN: mean of 10 per-run best test accuracies "
             r"($\pm 1\,$std)", y=1.01)
fig.tight_layout(rect=(0, 0.07, 1, 1))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(FIG, f"fig4_best_acc_bars.{ext}"), dpi=300)
plt.close(fig)

print("per-config figures:", len(os.listdir(PER)))
print("overview figures:", sorted(n for n in os.listdir(FIG) if n.endswith(".png")))
