"""Print grid-search progress from results/detail*.csv (read-only)."""
import collections
import csv
import glob
import os
import statistics
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
TOTAL_RUNS = 600
TOTAL_EPOCHS = 4500

rows = []
for path in sorted(glob.glob(os.path.join(OUT, "detail*.csv"))):
    with open(path, encoding="utf-8") as f:
        rows.extend(csv.DictReader(f))

groups = collections.defaultdict(list)
for r in rows:
    groups[(float(r["T"]), float(r["vth"]), int(r["epochs"]))].append(float(r["best_acc"]))

full = {k: v for k, v in groups.items() if len(v) == 10}
epochs_done = sum(int(r["epochs"]) for r in rows)
started = min((r["finished_at"] for r in rows), default=None)

print(f"runs      {len(rows)}/{TOTAL_RUNS}   complete groups {len(full)}/60")
print(f"epochs    {epochs_done}/{TOTAL_EPOCHS} ({100 * epochs_done / TOTAL_EPOCHS:.1f}%)")

if rows and epochs_done:
    # 8 个分片并行：150 个 run 的实际墙钟时间约为其耗时之和 / 8
    shards = 8
    work = 0.0
    for r in rows[-150:]:
        work += min(float(r["secs"]), 3600.0)
    ep_recent = sum(int(r["epochs"]) for r in rows[-150:])
    if work > 0:
        rate = ep_recent / (work / shards)
        print(f"rate      {rate * 3600:.0f} epochs/h (last {len(rows[-150:])} runs, {shards} shards) -> "
              f"eta {(TOTAL_EPOCHS - epochs_done) / rate / 3600:.1f} h")

print("\nT    vth   ep   n   mean    std     max     min")
for k in sorted(full):
    v = full[k]
    print(f"{k[0]:<4g} {k[1]:<5g} {k[2]:<4d} {len(v):<3d} {statistics.fmean(v):6.2f} {statistics.stdev(v):6.2f} "
          f"{max(v):7.2f} {min(v):7.2f}")

if full:
    best = max(full.items(), key=lambda kv: statistics.fmean(kv[1]))
    print(f"\nbest mean so far: T={best[0][0]:g} vth={best[0][1]:g} ep={best[0][2]} "
          f"-> {statistics.fmean(best[1]):.2f} +- {statistics.stdev(best[1]):.2f}")
