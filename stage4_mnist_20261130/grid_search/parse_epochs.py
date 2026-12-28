"""Parse per-epoch test accuracy out of the shard logs into epoch_acc.csv."""
import csv
import glob
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
LOGS = os.path.join(OUT, "logs")

RUN_RE = re.compile(r"\] T=(\S+) vth=(\S+) epochs=(\d+) run=(\d+)/(\d+) seed=(\d+)")
EP_RE = re.compile(r"^\s+epoch (\d+)/(\d+)\s+train\s+([\d.]+)s\s+test_acc\s+([\d.]+)%")

data = {}
order = []
current = None
for path in sorted(glob.glob(os.path.join(LOGS, "shard*.log"))):
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = RUN_RE.search(line)
            if m:
                current = (float(m.group(1)), float(m.group(2)), int(m.group(3)), int(m.group(4)))
                if current not in data:
                    data[current] = {}
                    order.append(current)
                continue
            m = EP_RE.match(line)
            if m and current is not None:
                data[current][int(m.group(1))] = float(m.group(4))

# pilot runs (T=2, vth=0.1, epochs=2) have no shard log: merge recovered values
pilot = os.path.join(OUT, "pilot_epochs.csv")
if os.path.exists(pilot):
    with open(pilot, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (float(r["T"]), float(r["vth"]), int(r["epochs"]), int(r["run"]))
            if key not in data:
                data[key] = {}
                order.append(key)
            data[key][int(r["epoch"])] = float(r["test_acc"])

# cross-check against detail_all.csv
detail = {}
with open(os.path.join(OUT, "detail_all.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        detail[(float(r["T"]), float(r["vth"]), int(r["epochs"]), int(r["run"]))] = r

missing_runs = [k for k in detail if k not in data]
incomplete = [k for k in data if len(data[k]) != k[2]]
wrong = []
for k, eps in data.items():
    if len(eps) == k[2] and k in detail:
        best = max(eps.values())
        if abs(best - float(detail[k]["best_acc"])) > 0.011:
            wrong.append((k, best, detail[k]["best_acc"]))

print(f"runs with epoch data: {len(data)}/{len(detail)}")
print(f"runs missing from logs: {len(missing_runs)}")
for k in missing_runs[:15]:
    print("  missing:", k)
print(f"incomplete epoch records: {len(incomplete)}")
for k in incomplete[:10]:
    print("  incomplete:", k, "got", sorted(data[k]))
print(f"best-acc mismatches vs detail_all.csv: {len(wrong)}")
for w in wrong[:10]:
    print("  mismatch:", w)

path = os.path.join(OUT, "epoch_acc.csv")
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["T", "vth", "epochs", "run", "epoch", "test_acc"])
    for k in order:
        for e in sorted(data[k]):
            w.writerow([f"{k[0]:g}", f"{k[1]:g}", k[2], k[3], e, f"{data[k][e]:.2f}"])
print("wrote", path)
