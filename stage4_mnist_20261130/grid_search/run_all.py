"""Launch N shards of run_grid.py, monitor progress, restart failed shards.

All shards append to results/detail_shard*ofN.csv, so an interrupted run resumes
from where it stopped; completed (T, vth, epochs, run) rows are skipped.
"""
import glob
import os
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(HERE, "results")
LOGDIR = os.path.join(OUT, "logs")
N = int(os.environ.get("SHARDS", "8"))
TOTAL_RUNS = 60 * 10
MAX_RESTARTS = 3

os.makedirs(LOGDIR, exist_ok=True)


def launch(i, attempt):
    log_path = os.path.join(LOGDIR, f"shard{i}.log")
    log = open(log_path, "a" if attempt else "w", encoding="utf-8", buffering=1)
    log.write(f"\n=== shard {i} attempt {attempt + 1} at {datetime.now():%Y-%m-%d %H:%M:%S} ===\n")
    p = subprocess.Popen(
        [sys.executable, os.path.join(HERE, "run_grid.py"),
         "--shard", str(i), "--num-shards", str(N)],
        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=ROOT,
    )
    return p, log


def count_done():
    n = 0
    for path in glob.glob(os.path.join(OUT, "detail*.csv")):
        with open(path, encoding="utf-8") as f:
            n += max(0, sum(1 for _ in f) - 1)
    return n


procs = {}
for i in range(N):
    procs[i] = (*launch(i, 0), 0)
print(f"[{datetime.now():%H:%M:%S}] launched {N} shards, {count_done()}/{TOTAL_RUNS} runs already done", flush=True)

t0 = time.perf_counter()
done0 = count_done()
last_report = 0.0
while True:
    alive = 0
    for i, (p, log, attempt) in list(procs.items()):
        rc = p.poll()
        if rc is None:
            alive += 1
        elif rc != 0:
            if attempt + 1 < MAX_RESTARTS:
                log.write(f"=== shard {i} exited {rc}, restarting ===\n")
                log.close()
                procs[i] = (*launch(i, attempt + 1), attempt + 1)
                alive += 1
            else:
                print(f"[{datetime.now():%H:%M:%S}] shard {i} failed repeatedly (rc={rc}), giving up on it", flush=True)
        else:
            log.close()
            procs.pop(i)
            print(f"[{datetime.now():%H:%M:%S}] shard {i} finished cleanly", flush=True)

    done = count_done()
    elapsed = time.perf_counter() - t0
    if elapsed - last_report > 600 or done >= TOTAL_RUNS:
        last_report = elapsed
        rate = (done - done0) / elapsed if elapsed > 0 and done > done0 else 0
        eta_h = (TOTAL_RUNS - done) / rate / 3600 if rate > 0 else float("nan")
        print(f"[{datetime.now():%H:%M:%S}] progress {done}/{TOTAL_RUNS} runs, "
              f"{alive} shards alive, elapsed {elapsed / 3600:.2f}h, eta {eta_h:.2f}h", flush=True)

    if not procs and done >= TOTAL_RUNS:
        break
    if not procs and done < TOTAL_RUNS:
        print(f"[{datetime.now():%H:%M:%S}] no shards left but only {done}/{TOTAL_RUNS} done", flush=True)
        break
    time.sleep(30)

print(f"[{datetime.now():%H:%M:%S}] all shards done, {count_done()}/{TOTAL_RUNS} runs", flush=True)
sys.path.insert(0, HERE)
from run_grid import detail_files, write_summary  # noqa: E402

groups, rows = write_summary(OUT, os.path.join(OUT, "summary.csv"))
print(f"summary written: {rows} runs in {groups} groups", flush=True)
