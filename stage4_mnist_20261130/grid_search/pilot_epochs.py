"""Per-epoch test accuracy of the 10 pilot runs (T=2, vth=0.1, epochs=2),
recovered from the original console output. Cross-checked against detail.csv:
max(epoch1, epoch2) == best_acc and epoch2 == final_acc for all 10 runs.
"""
import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")

PILOT = {
    1: (40.27, 53.22),
    2: (55.66, 42.43),
    3: (46.81, 69.36),
    4: (50.63, 60.24),
    5: (72.29, 61.77),
    6: (55.58, 65.11),
    7: (31.55, 74.55),
    8: (27.20, 59.34),
    9: (48.65, 47.02),
    10: (56.09, 59.80),
}

# verify against detail.csv
det = {}
with open(os.path.join(OUT, "detail.csv"), encoding="utf-8") as f:
    for r in csv.DictReader(f):
        det[int(r["run"])] = r
for run, (e1, e2) in PILOT.items():
    assert abs(max(e1, e2) - float(det[run]["best_acc"])) < 0.011, ("best mismatch", run)
    assert abs(e2 - float(det[run]["final_acc"])) < 0.011, ("final mismatch", run)
print("pilot epoch values verified against detail.csv")

path = os.path.join(OUT, "pilot_epochs.csv")
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["T", "vth", "epochs", "run", "epoch", "test_acc"])
    for run, (e1, e2) in sorted(PILOT.items()):
        w.writerow([2, 0.1, 2, run, 1, f"{e1:.2f}"])
        w.writerow([2, 0.1, 2, run, 2, f"{e2:.2f}"])
print("wrote", path)
