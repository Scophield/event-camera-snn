"""Merge, validate and summarise the finished grid search (read-only inputs)."""
import collections
import csv
import glob
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
FIELDS = ["T", "vth", "epochs", "run", "seed", "best_acc", "best_epoch", "final_acc", "secs", "finished_at"]

rows = []
for path in sorted(glob.glob(os.path.join(OUT, "detail*.csv"))):
    if os.path.basename(path) == "detail_all.csv":
        continue
    with open(path, encoding="utf-8") as f:
        rows.extend(csv.DictReader(f))

# dedup by (T, vth, epochs, run), keep the first occurrence
seen = {}
for r in rows:
    key = (float(r["T"]), float(r["vth"]), int(r["epochs"]), int(r["run"]))
    if key not in seen:
        seen[key] = r
dups = len(rows) - len(seen)
rows = list(seen.values())
rows.sort(key=lambda r: (float(r["T"]), float(r["vth"]), int(r["epochs"]), int(r["run"])))

groups = collections.defaultdict(list)
for r in rows:
    groups[(float(r["T"]), float(r["vth"]), int(r["epochs"]))].append(float(r["best_acc"]))

print(f"rows={len(rows)}  duplicates_removed={dups}  groups={len(groups)}")
bad = [(k, len(v)) for k, v in groups.items() if len(v) != 10]
print("groups without exactly 10 runs:", bad or "none")
vals = [float(r["best_acc"]) for r in rows]
print(f"acc range {min(vals):.2f}..{max(vals):.2f}  mean {statistics.fmean(vals):.2f}")

with open(os.path.join(OUT, "detail_all.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=FIELDS)
    w.writeheader()
    w.writerows(rows)

summary = []
for k in sorted(groups):
    v = groups[k]
    n = len(v)
    mean = statistics.fmean(v)
    std = statistics.stdev(v)
    summary.append(dict(T=k[0], vth=k[1], epochs=k[2], runs=n, mean_acc=round(mean, 2),
                        std_acc=round(std, 2), sem_acc=round(std / n ** 0.5, 2),
                        max_acc=round(max(v), 2), min_acc=round(min(v), 2),
                        median_acc=round(statistics.median(v), 2)))

with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
    w.writeheader()
    w.writerows(summary)

by_mean = sorted(summary, key=lambda s: -s["mean_acc"])
by_max = sorted(summary, key=lambda s: -s["max_acc"])

lines = ["# Stage4 二值 SNN 网格搜索结果", "",
         f"- 组合数：60（T×vth×epoch），每组 10 次独立训练，共 {len(rows)} 次",
         "- 单次 run 指标：该 run 内最好的 epoch 测试准确率（与原代码 best_acc 一致）",
         "- 全部在 GPU 上训练，模型逐行复制自 `cuda/stage4_*_runbycuda.py`",
         "", "## 按 T 分组（mean ± std，括号内为 max）", "",
         "| vth | epoch | T=2 | T=4 | T=6 |", "|---|---|---|---|---|"]

lookup = {(s["T"], s["vth"], s["epochs"]): s for s in summary}
for vth in (0.1, 0.5, 1.0, 1.5, 2.0):
    for ep in (2, 4, 8, 16):
        cells = []
        for T in (2, 4, 6):
            s = lookup[(T, vth, ep)]
            cells.append(f"{s['mean_acc']:.2f} ± {s['std_acc']:.2f} ({s['max_acc']:.2f})")
        lines.append(f"| {vth:g} | {ep} | " + " | ".join(cells) + " |")

lines += ["", "## 按 mean 排序前 12 组", "", "| T | vth | epoch | mean | std | max | min |", "|---|---|---|---|---|---|---|"]
for s in by_mean[:12]:
    lines.append(f"| {s['T']:g} | {s['vth']:g} | {s['epochs']} | {s['mean_acc']:.2f} | {s['std_acc']:.2f} | "
                 f"{s['max_acc']:.2f} | {s['min_acc']:.2f} |")

lines += ["", "## 按 max 排序前 8 组", "", "| T | vth | epoch | max | mean | std |", "|---|---|---|---|---|---|"]
for s in by_max[:8]:
    lines.append(f"| {s['T']:g} | {s['vth']:g} | {s['epochs']} | {s['max_acc']:.2f} | {s['mean_acc']:.2f} | {s['std_acc']:.2f} |")

with open(os.path.join(OUT, "report.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("\nbest mean:", by_mean[0])
print("best max :", by_max[0])
print("wrote detail_all.csv / summary.csv / report.md")
