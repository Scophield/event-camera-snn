"""Stage4 二值 SNN 参数网格搜索：T x vth x epochs，每组独立跑 N 次。

每组 (=T, vth, epochs) 跑 `--runs` 次；每次 run 取「run 内最好的 epoch 测试准确率」。
所有明细逐行追加到 detail.csv（可断点续跑），汇总 mean/std/max/min 到 summary.csv。
不保存权重、不画图（因此不引入 matplotlib，也不调用 torch.save）。

用法示例：
  python grid_search/run_grid.py --T 2 --vth 0.1 --epochs 2 --runs 10
  python grid_search/run_grid.py                    # 跑全部 60 组 / 每组 10 次
  python grid_search/run_grid.py --shard 0 --num-shards 3   # 并行分片
"""

import argparse
import csv
import hashlib
import os
import statistics
import sys
import time
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

# ---------------------------------------------------------------- 模型（与原 cuda/*.py 一致）
class BinaryActivation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.sign(x)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        grad = grad_output.clone()
        grad = grad * ((x >= -1.0) & (x <= 1.0)).float()
        return grad


def binary_act(x):
    return BinaryActivation.apply(x)


class SpikeSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mem, v_th):
        ctx.save_for_backward(mem, torch.tensor(v_th))
        return (mem >= v_th).float()

    @staticmethod
    def backward(ctx, grad_output):
        mem, v_th = ctx.saved_tensors
        grad = grad_output.clone()
        grad = grad * ((mem >= v_th - 1.0) & (mem <= v_th + 1.0)).float()
        return grad, None


def spike_ste(mem, v_th):
    return SpikeSTE.apply(mem, v_th)


class Stage4_BinarizedSNN(nn.Module):
    def __init__(self, T=2, v_th=0.1):
        super().__init__()
        self.T = T
        self.v_th = v_th
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.bn_fc1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 10)
        self.mem_conv1 = None
        self.mem_conv2 = None
        self.mem_fc1 = None

    def reset_mem(self):
        self.mem_conv1 = None
        self.mem_conv2 = None
        self.mem_fc1 = None

    def forward(self, x):
        self.reset_mem()
        time_outputs = []
        for _ in range(self.T):
            xi = self.bn1(self.conv1(x))
            xi = binary_act(xi)
            if self.mem_conv1 is None:
                self.mem_conv1 = torch.zeros_like(xi)
            self.mem_conv1 = self.mem_conv1 + xi
            spike1 = spike_ste(self.mem_conv1, self.v_th)
            self.mem_conv1 = self.mem_conv1 * (1 - spike1)
            xi = F.max_pool2d(spike1, 2)

            xi = self.bn2(self.conv2(xi))
            xi = binary_act(xi)
            if self.mem_conv2 is None:
                self.mem_conv2 = torch.zeros_like(xi)
            self.mem_conv2 = self.mem_conv2 + xi
            spike2 = spike_ste(self.mem_conv2, self.v_th)
            self.mem_conv2 = self.mem_conv2 * (1 - spike2)
            xi = F.max_pool2d(spike2, 2)

            xi = torch.flatten(xi, 1)
            xi = self.bn_fc1(self.fc1(xi))
            xi = binary_act(xi)
            if self.mem_fc1 is None:
                self.mem_fc1 = torch.zeros_like(xi)
            self.mem_fc1 = self.mem_fc1 + xi
            spike_fc = spike_ste(self.mem_fc1, self.v_th)
            self.mem_fc1 = self.mem_fc1 * (1 - spike_fc)
            xi = spike_fc

            time_outputs.append(self.fc2(xi))

        final = torch.mean(torch.stack(time_outputs, dim=0), dim=0)
        return F.log_softmax(final, dim=1)


# ---------------------------------------------------------------- 数据
TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

FIELDS = ["T", "vth", "epochs", "run", "seed", "best_acc", "best_epoch",
          "final_acc", "secs", "finished_at"]


def seed_for(T, vth, epochs, run):
    """稳定可复现、且不同组/不同次之间互不相同的种子。"""
    key = f"{T}|{vth}|{epochs}|{run}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "little") % (2 ** 31 - 1)


def set_seed(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    for data, target in loader:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        out = model(data)
        loss_sum += F.nll_loss(out, target, reduction="sum").item()
        correct += out.argmax(1).eq(target).sum().item()
        total += target.numel()
    model.train()
    return 100.0 * correct / total, loss_sum / total


def run_once(T, vth, epochs, seed, train_loader, test_loader, device, verbose):
    set_seed(seed)
    model = Stage4_BinarizedSNN(T=T, v_th=vth).to(device)
    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = -1.0
    best_epoch = 0
    final_acc = 0.0
    t0 = time.perf_counter()
    model.train()
    for epoch in range(1, epochs + 1):
        te0 = time.perf_counter()
        for data, target in train_loader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.nll_loss(model(data), target)
            loss.backward()
            optimizer.step()
        train_secs = time.perf_counter() - te0

        test_acc, test_loss = evaluate(model, test_loader, device)
        final_acc = test_acc
        if test_acc > best_acc:
            best_acc, best_epoch = test_acc, epoch
        if verbose:
            print(f"    epoch {epoch}/{epochs}  train {train_secs:5.1f}s  "
                  f"test_acc {test_acc:6.2f}%  (best {best_acc:6.2f}%)", flush=True)
        scheduler.step()

    return best_acc, best_epoch, final_acc, time.perf_counter() - t0


def detail_files(out_dir):
    return sorted(os.path.join(out_dir, n) for n in os.listdir(out_dir)
                  if n.startswith("detail") and n.endswith(".csv"))


def load_done(out_dir):
    done = set()
    for path in detail_files(out_dir):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                done.add((float(row["T"]), float(row["vth"]), int(row["epochs"]), int(row["run"])))
    return done


def write_summary(out_dir, summary_path):
    rows = []
    for path in detail_files(out_dir):
        with open(path, newline="", encoding="utf-8") as f:
            rows.extend(list(csv.DictReader(f)))
    groups = {}
    for r in rows:
        key = (float(r["T"]), float(r["vth"]), int(r["epochs"]))
        groups.setdefault(key, []).append(float(r["best_acc"]))
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["T", "vth", "epochs", "runs", "mean_acc", "std_acc", "sem_acc",
                    "max_acc", "min_acc", "median_acc"])
        for (T, vth, epochs), vals in sorted(groups.items()):
            n = len(vals)
            mean = statistics.fmean(vals)
            std = statistics.stdev(vals) if n > 1 else 0.0
            sem = std / (n ** 0.5) if n > 1 else 0.0
            w.writerow([f"{T:g}", f"{vth:g}", epochs, n, f"{mean:.4f}", f"{std:.4f}",
                        f"{sem:.4f}", f"{max(vals):.2f}", f"{min(vals):.2f}",
                        f"{statistics.median(vals):.2f}"])
    return len(groups), len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", nargs="+", type=int, default=[2, 4, 6])
    ap.add_argument("--vth", nargs="+", type=float, default=[0.1, 0.5, 1.0, 1.5, 2.0])
    ap.add_argument("--epochs", nargs="+", type=int, default=[2, 4, 8, 16])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=0, help="DataLoader num_workers (0: 沙箱下多进程管道不可用)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--quiet-epochs", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.num_shards > 1:
        detail_path = os.path.join(args.out_dir, f"detail_shard{args.shard}of{args.num_shards}.csv")
    else:
        detail_path = os.path.join(args.out_dir, "detail.csv")
    summary_path = os.path.join(args.out_dir, "summary.csv")
    done = load_done(args.out_dir)

    device = torch.device(args.device)
    torch.backends.cudnn.benchmark = True

    train_set = datasets.MNIST(DATA_ROOT, train=True, download=True, transform=TRANSFORM)
    test_set = datasets.MNIST(DATA_ROOT, train=False, download=True, transform=TRANSFORM)
    nw = args.workers
    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=64, shuffle=True, num_workers=nw, pin_memory=True,
        persistent_workers=nw > 0)
    test_loader = torch.utils.data.DataLoader(
        test_set, batch_size=1000, shuffle=False, num_workers=nw, pin_memory=True,
        persistent_workers=nw > 0)

    configs = [(T, vth, ep) for T in args.T for vth in args.vth for ep in args.epochs]
    if args.num_shards > 1:
        # 按估算代价 (epochs * T) 做 LPT 均衡，避免某个分片全是 epoch=16 的重活
        order = sorted(configs, key=lambda c: (-(c[2] * c[0]), c))
        loads = [0.0] * args.num_shards
        assign = {}
        for c in order:
            s = min(range(args.num_shards), key=lambda k: loads[k])
            assign[c] = s
            loads[s] += c[2] * c[0]
        configs = [c for c in configs if assign[c] == args.shard]
    total_runs = sum(1 for c in configs for r in range(1, args.runs + 1)
                     if (float(c[0]), float(c[1]), c[2], r) not in done)
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] device={device} shard={args.shard}/{args.num_shards} "
          f"configs={len(configs)} pending_runs={total_runs} out={args.out_dir}", flush=True)

    new_file = not os.path.exists(detail_path)
    global_t0 = time.perf_counter()
    finished = 0
    for (T, vth, epochs) in configs:
        for run in range(1, args.runs + 1):
            key = (float(T), float(vth), int(epochs), run)
            if key in done:
                continue
            seed = seed_for(T, vth, epochs, run)
            print(f"[{datetime.now():%H:%M:%S}] T={T} vth={vth} epochs={epochs} run={run}/{args.runs} "
                  f"seed={seed}", flush=True)
            best_acc, best_epoch, final_acc, secs = run_once(
                T, vth, epochs, seed, train_loader, test_loader, device,
                verbose=not args.quiet_epochs)
            with open(detail_path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(FIELDS)
                    new_file = False
                w.writerow([f"{T:g}", f"{vth:g}", epochs, run, seed, f"{best_acc:.2f}",
                            best_epoch, f"{final_acc:.2f}", f"{secs:.1f}",
                            f"{datetime.now():%Y-%m-%d %H:%M:%S}"])
            done.add(key)
            finished += 1
            elapsed = time.perf_counter() - global_t0
            eta = elapsed / finished * (total_runs - finished) if finished else 0
            print(f"    -> best {best_acc:.2f}% (epoch {best_epoch})  {secs:.1f}s  "
                  f"[{finished}/{total_runs}, elapsed {elapsed/60:.1f}min, eta {eta/60:.1f}min]",
                  flush=True)

    n_groups, n_rows = write_summary(args.out_dir, summary_path) if detail_files(args.out_dir) else (0, 0)
    print(f"\nDone. detail={detail_path} ({n_rows} runs)  summary={summary_path} ({n_groups} groups)",
          flush=True)


if __name__ == "__main__":
    main()
