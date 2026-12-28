"""Build wide-format CSVs ready to import into Tencent Docs charts."""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

rows = []
with open(os.path.join(OUT, "summary.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        rows.append({k: (float(v) if k not in ("T", "vth", "epochs", "runs") else
                         (int(v) if k in ("epochs", "runs") else float(v))) for k, v in r.items()})

T = [2.0, 4.0, 6.0]
VTH = [0.1, 0.5, 1.0, 1.5, 2.0]
EP = [2, 4, 8, 16]


def cell(T_, vth, ep):
    for r in rows:
        if abs(r["T"] - T_) < 1e-9 and abs(r["vth"] - vth) < 1e-9 and r["epochs"] == ep:
            return r["mean_acc"], r["std_acc"]
    return None, None


# 1) 固定 epoch：x = vth，系列 = T（每组带 mean/std）
for ep in EP:
    path = os.path.join(OUT, f"tencent_by_epoch_ep{ep}.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["vth"] + [f"T{int(t)}_mean" for t in T] + [f"T{int(t)}_std" for t in T])
        for vth in VTH:
            line = [f"{vth:g}"]
            line += [f"{cell(t, vth, ep)[0]:.2f}" for t in T]
            line += [f"{cell(t, vth, ep)[1]:.2f}" for t in T]
            w.writerow(line)

# 2) 固定 T：x = epoch，系列 = vth（每组带 mean/std）
for t in T:
    path = os.path.join(OUT, f"tencent_by_T_T{int(t)}.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + [f"v{vth:g}_mean" for vth in VTH] + [f"v{vth:g}_std" for vth in VTH])
        for ep in EP:
            line = [ep]
            line += [f"{cell(t, vth, ep)[0]:.2f}" for vth in VTH]
            line += [f"{cell(t, vth, ep)[1]:.2f}" for vth in VTH]
            w.writerow(line)

# 3) 长表（想自己透视用）
with open(os.path.join(OUT, "tencent_long.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["T", "vth", "epoch", "mean", "std", "sem", "max", "min"])
    for r in sorted(rows, key=lambda r: (r["T"], r["vth"], r["epochs"])):
        w.writerow([f"{r['T']:g}", f"{r['vth']:g}", r["epochs"], f"{r['mean_acc']:.2f}",
                    f"{r['std_acc']:.2f}", f"{r['sem_acc']:.2f}", f"{r['max_acc']:.2f}", f"{r['min_acc']:.2f}"])

print("wrote:")
for n in sorted(os.listdir(OUT)):
    if n.startswith("tencent_"):
        print(" ", n)
