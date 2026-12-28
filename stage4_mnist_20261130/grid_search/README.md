# Stage4 二值 SNN 网格搜索 —— 实验记录

> 本文件夹是一次完整网格搜索的全部记录：脚本、原始数据、日志、图表和本说明。
> 目的：在 MNIST 上对 Stage4 二值脉冲神经网络的 `T`、`vth`、`epoch` 做 60 组网格搜索，
> 每组独立训练 10 次，共 **600 次 run**，用 10 次的均值 ± 标准差做 error bar。

## 1. 环境

| 项目 | 值 |
|---|---|
| 系统 / 设备 | Windows，NVIDIA GeForce RTX 5070 Ti Laptop GPU（12 GB 显存），32 逻辑核 |
| Python | 3.14.6 |
| PyTorch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| CUDA | 12.8 |
| 其余依赖 | numpy 2.5.2，matplotlib 3.11.2（仅画图脚本用到） |
| 数据 | MNIST，放在 `stage4_mnist_20261130/data/`（脚本会自动 `download=True`；`data/` 被仓库 `.gitignore` 忽略） |

运行时间：**2026-11-30 16:48 → 2026-12-01 23:18**（跨度 30.5 h，其中两次系统睡眠暂停约
14.2 h + 6.4 h，实际计算约 10 h）。8 个进程并行，600 次 run 共 4500 个 epoch。

## 2. 模型与训练配方（与 `cuda/stage4_*_runbycuda.py` 相同）

- 网络：`conv1(1→16, 3×3, bias=False) + BN1 + sign STE` →
  `pool2` → `conv2(16→32, 3×3, bias=False) + BN2 + sign STE` →
  `pool2` → `fc1(32·7·7→128) + BN + sign STE` → `fc2(128→10)`。
- LIF：`mem += binary_act(x)`；`spike = (mem >= v_th)`；硬重置 `mem *= (1 - spike)`。
  `SpikeSTE` 反向用 `mem ∈ [v_th-1, v_th+1]` 的矩形窗口。
- 读出：把 T 个时间步的 logits 求平均，再 `log_softmax`。
- 超参：Adam `lr=5e-4`，`weight_decay=2e-4`，batch 64，`CosineAnnealingLR(T_max=epochs)`。
- 数据：MNIST + `ToTensor()` + `Normalize((0.1307,), (0.3081,))`。

## 3. 原始代码 → 网格脚本的改动

原始 `cuda/` 下有 60 个脚本（一个 (T, vth, epoch) 一个），每个只跑 1 次、每 epoch 同时评估
train/test 并画 Loss+Acc 曲线、保存 `best.pt`。网格脚本 `run_grid.py` 的改动：

1. 模型 `forward` 逐行照抄，**已做等价性验证**：
   - 同一 `state_dict` 下两版前向输出最大差 **0.0**；
   - 喂完全相同的一批数据训练 300 step，两版权重最大差 **1.8e-7**，test acc 都是 **83.47%**。
2. **去掉**每 epoch 的训练集评估（train loss / train acc）、保存权重、画图 —— 为了省时间
   （训练集评估约多花 30% 时间）。因此本次 600 次只记录了 **test acc**，没有 loss 和
   train acc（见第 6 节“已知限制”）。
3. **增加**：每组 10 次独立 run；每个 (T, vth, epoch, run) 对应一个确定的 seed
   （`sha256("T|vth|epochs|run")[:4] % (2**31-1)`）；每 epoch 的 test acc 写 CSV；
   断点续跑（已完成的 run 跳过）；8 分片并行。
4. seed 只保证“可复现地初始化”，**不保证逐位可复现**：`cudnn.benchmark=True` 会按耗时选
   不同卷积算法，同一个 seed 前后两次也能差几个百分点（实测重跑最早 10 次 pilot 时，结果
   与原始记录完全不同）。要做严格复现需固定 cuDNN 算法并关掉 benchmark。

## 4. 过程时间线

| 时间 | 事件 |
|---|---|
| 2026-11-30 16:40 | 开始。首次运行因 Windows 文件权限被拒，修复 `D:\paper` 权限后继续 |
| 16:47–16:56 | pilot：T=2 / vth=0.1 / epoch=2 跑 10 次（最早 10 次，日志当时没落盘） |
| 16:59 | 原版 `cuda` 脚本单跑一次：epoch1 16.23% / epoch2 21.30%；CPU 版 4.28% / 21.59%。旧图上有 86.7%。→ 单次 run 方差极大，必须重复 10 次 |
| 17:09 | 启动全量网格：8 个分片进程（`run_all.py`），按 `epochs × T` 做 LPT 均衡，每片约 75 次 run |
| 11-30 22:04 → 12-01 12:18 | 系统睡眠，进程挂起，醒来自动继续（日志里个别 epoch 的耗时因此变成几万秒，只影响耗时列） |
| 12-01 16:54 → 23:18 | 第二次睡眠，之后继续 |
| 12-01 23:18 | 600/600 完成（60 组 × 10 次），4500/4500 epoch |

运行期间用 `progress.py` 看进度；`run_all.py` 负责启动 8 个分片、失败自动重启、每 10 分钟
打印进度。

## 5. 指标定义（重点，别弄混）

| 指标 | 文件 | 定义 |
|---|---|---|
| **per-run best** | `summary.csv` 的 `mean_acc / std_acc` | 先对每次 run 取「该 run 所有 epoch 中最高的 test acc」= `best_acc`，再对 10 次 run 求均值和样本标准差（ddof=1）。**这是最初需求“每次都保留该次最好的数据”对应的指标** |
| per-run best 的其他统计 | `summary.csv` | `sem_acc = std/√10`，`max_acc / min_acc / median_acc` 为 10 个 `best_acc` 的最大/最小/中位数 |
| **per-epoch test acc** | `epoch_acc.csv` | 每次 run 每个 epoch 的 test acc，共 4500 行。`per_config/` 曲线图用它按 epoch 求 mean±std |
| 单次 run 明细 | `detail_all.csv` | 每次 run 一行：`best_acc`、`best_epoch`（最优出现在第几个 epoch）、`final_acc`（最后一个 epoch 的 acc）、`secs`、`finished_at` |

> 注意：`summary.csv` 里的 mean 是“10 个最大值”的均值，比“随机抽一次 run”的期望略高
> （best-of-10 偏差）；写论文时最好注明这是 best-of-10-runs 的均值，或另跑一次独立测试验证。
> 另外 `epoch_acc.csv` 里逐 epoch 的均值（例如 T=2/vth=0.1 的 epoch=2 为 48.47）和
> `summary.csv` 的 `best_acc` 均值（61.82）不是同一个东西。

## 6. 结果摘要

按 `summary.csv` 的 mean 排序，前 10 组：

| T | vth | epoch | mean | std | max | min |
|---|---|---|---|---|---|---|
| 6 | 1.0 | 8 | **83.98** | 2.73 | 87.22 | 79.75 |
| 6 | 0.5 | 8 | 82.55 | 4.53 | 87.35 | 71.99 |
| 6 | 0.1 | 8 | 81.62 | 3.60 | 87.69 | 76.99 |
| 6 | 0.1 | 16 | 80.21 | 6.93 | 85.31 | 61.91 |
| 4 | 0.5 | 16 | 79.99 | 3.30 | 86.03 | 75.47 |
| 6 | 0.5 | 16 | 79.46 | 5.23 | 87.57 | 71.57 |
| 6 | 0.5 | 4 | 78.67 | 4.41 | 86.19 | 72.60 |
| 4 | 0.1 | 8 | 78.28 | 5.39 | 83.87 | 67.04 |
| 4 | 0.1 | 16 | 76.85 | 3.15 | 79.71 | 68.67 |
| 4 | 0.5 | 8 | 76.73 | 9.62 | 87.58 | 56.42 |

- **最佳（按 mean）：T=6 / vth=1.0 / epoch=8 → 83.98 ± 2.73%**（max 87.22，min 79.75，
  median 84.58）—— 又高又稳的一组。
- **单次最高**：90.02%（T=6 / vth=1.0 / epoch=16），但同组 mean 63.88 ± 21.92，
  10 次里最低 27.77 —— 不建议拿单次最高写进论文。
- 600 次全部 best 的平均 49.31%，范围 7.89–90.02%。
- **vth ≥ 1.5 在 T=4/6 上全部崩到 13–16%**：二值激活每一步只有 ±1 的膜电位累加，
  阈值 1.5 以上要第 2 个时间步才可能发放，T 越大脉冲越稀，网络几乎死掉。
- 非单调明显：例如 T=6 / vth=0.1，epoch=2/4/8/16 分别是 73.25 / **32.35** / 81.62 /
  80.21 —— 不是越久越好，中间有崩塌区。
- 方差普遍偏大，最大的 std 是 27.59（T=2 / vth=1.0 / epoch=16），说明训练对初始化、
  batch 顺序很敏感；误差棒是训练随机性，不是测试集抽样误差。

完整 60 组见 `results/summary.csv` 与 `figures/` 下的图。

## 7. 已知限制（诚实记录）

1. **只记录了 test acc**。train loss / test loss / train acc 没有记录（为了省时间跳过了
   每 epoch 的训练集评估），也没有保存权重。因此 `cuda/` 原脚本那种「Loss Curve + Accuracy
   Curve，各有 Train/Test 两条线」的 4 条线误差棒图 **无法从现有数据做出**；要的话必须
   重新训练并记录这 4 个指标（全 60 组约 15–20 h）。
2. 最早 10 次 pilot（T=2/vth=0.1/epoch=2）当时没有保存分片日志。现在 `pilot_epochs.csv`
   里的 20 行是从控制台输出恢复的，并且用 `max(epoch1, epoch2) == best_acc`、
   `epoch2 == final_acc` 校验过（全部一致）。尝试过用相同 seed 重跑这 10 次，但结果对不上
   （见第 3 节第 4 点），因此**没有**用重跑结果替换原始数据。
3. 运行期间机器睡眠两次，个别 run 的 `secs` 被记成几万秒；只影响耗时列，
   `best_acc / test_acc` 不受影响（已核对 `summary.csv` 与 `detail_all.csv` 完全一致）。
4. 没保存模型权重和训练曲线图（按当时“不需要权重、不要图片”的要求）；图表全部由
   `results/` 里的 CSV 重新生成。

## 8. 文件说明

### 脚本（本文件夹）

| 文件 | 作用 |
|---|---|
| `run_grid.py` | 主脚本：单进程跑一个/多个配置，支持 `--T --vth --epochs --runs --shard --num-shards`，写 `results/detail*.csv`，可断点续跑 |
| `run_all.py` | 启动 `SHARDS`（默认 8）个 `run_grid.py` 分片；失败自动重启（最多 3 次）；每 10 分钟打印进度；结束时写 `summary.csv` |
| `progress.py` | 读取 `detail*.csv` 打印进度、已完成组和 ETA（只读） |
| `finalize.py` | 合并 8 个分片明细 → `detail_all.csv`；去重校验；生成 `summary.csv` 与 `report.md` |
| `parse_epochs.py` | 从 `logs/shard*.log` 解析逐 epoch test acc → `epoch_acc.csv`（并合并 `pilot_epochs.csv`）；用 `detail_all.csv` 交叉校验 |
| `pilot_epochs.py` | 最早 10 次 pilot 的逐 epoch 数值（从控制台恢复）+ 与 `detail.csv` 的一致性断言 |
| `make_figures.py` | fig1（vth 横轴，epoch=8/16）、fig2（epoch 横轴，按 T 分面板）；`--err std|sem` |
| `make_all_figures.py` | fig3（vth 横轴，4 个 epoch 面板）、fig4（60 组柱状）、`per_config/` 60 组各自曲线 |
| `make_template_figures.py` | 按用户腾讯文档模板重做的 3 张中文图（T=2/4/6，vth 5 条线，带误差棒） |
| `make_tencent_data.py` | 生成给腾讯文档/表格用的宽表 `tencent_*.csv` |
| `requirements.txt` | 依赖版本 |

### 结果（`results/`）

| 文件 | 内容 |
|---|---|
| `detail_all.csv` | **600 行**，每次 run 一行。列：`T, vth, epochs, run, seed, best_acc, best_epoch, final_acc, secs, finished_at` |
| `summary.csv` | **60 行**，每组一行。列：`T, vth, epochs, runs, mean_acc, std_acc, sem_acc, max_acc, min_acc, median_acc` |
| `epoch_acc.csv` | **4500 行**，每个 run 每个 epoch 一行。列：`T, vth, epochs, run, epoch, test_acc` |
| `pilot_epochs.csv` | 最早 10 次 pilot 的 20 行逐 epoch 记录（恢复数据） |
| `detail.csv` | pilot 10 次 run 的明细（`detail_all.csv` 已包含） |
| `detail_shard0of8.csv` … `detail_shard7of8.csv` | 8 个分片的原始明细（合并前） |
| `logs/shard0.log` … `shard7.log` | 8 个分片原始控制台日志（本地文件；仓库的 `.gitignore` 忽略 `logs/`，未随仓库提交，逐 epoch 数据见 `epoch_acc.csv`） |
| `tencent_by_epoch_ep{2,4,8,16}.csv` | 固定 epoch：行 vth，列 T 的 mean/std |
| `tencent_by_T_T{2,4,6}.csv` | 固定 T：行 epoch，列 vth 的 mean/std |
| `tencent_long.csv` | 长表（T, vth, epoch, mean, std, sem, max, min） |
| `report.md` | 60 组的结果表（透视表 + mean 排名 + max 排名），由 `finalize.py` 生成 |

### 图表（`figures/`）

| 文件 | 内容 |
|---|---|
| `fig1_acc_vs_vth.{png,pdf}` | vth 横轴、series=T、epoch=8/16 两个面板（per-run best mean±std） |
| `fig2_acc_vs_epoch.{png,pdf}` | epoch 横轴、series=vth、按 T 三面板（per-run best mean±std） |
| `fig3_acc_vs_vth.{png,pdf}` | vth 横轴、4 个 epoch 面板、series=T（覆盖全部 60 组） |
| `fig4_best_acc_bars.{png,pdf}` | 60 组柱状：T 三面板 × vth 分组 × epoch 四色，误差棒 = std |
| `per_config/acc_T{T}_vth{V}_epoch{E}.{png,pdf}` | 60 组各一张：横轴 epoch，mean±std，灰色细线 = 10 次各自曲线，标题写 per-run best |
| `template/fig_vth_effect_T{2,4,6}_errorbar.{png,pdf}` | 用户模板版式（中文标题、epoch 类别轴、5 条 vth 线、数值标注、底部图例）+ 误差棒 |
| `README.md` | 图表命名、指标区别、重新生成命令 |
| `figures.zip`（本地，未提交） | 全部图片打包 |

## 9. 复现步骤

```powershell
# 依赖（Python 3.14 环境已装好，见 requirements.txt）
python -m pip install -r grid_search/requirements.txt

# 单组：T=2, vth=0.1, epoch=2, 10 次
python grid_search/run_grid.py --T 2 --vth 0.1 --epochs 2 --runs 10

# 全量 60 组 × 10 次（8 分片，约 10 小时有效计算）
$env:SHARDS = "8"
python grid_search/run_all.py

# 汇总与图
python grid_search/finalize.py
python grid_search/parse_epochs.py
python grid_search/make_all_figures.py
python grid_search/make_template_figures.py
```

- 数据：MNIST 放 `stage4_mnist_20261130/data/`；缺失时脚本会自动下载。
- 断点续跑：`run_grid.py` 会读 `results/detail*.csv` 跳过已完成的 (T,vth,epochs,run)；
  重新跑全量直接再启动即可。
- 随机种子：`seed = sha256("T|vth|epochs|run")[:4] % (2**31-1)`。
- 跑之前建议关掉系统自动睡眠，否则会像本次一样中途暂停（不影响正确性，只影响时间）。

## 10. 待办 / 需要确认

1. **老师的 GitHub 仓库**：需要通过链接拿到“老师上传 GitHub 的内容”并复现（尚未拿到地址）。
2. 如果老师要求 Loss / Train Acc 的误差棒（4 条线）：需要重新训练 60 组 × 10 次并记录
   train/test loss、train/test acc（约 15–20 小时），本次数据无法补出。
3. 论文若用 `summary.csv` 的 best-of-10 均值，建议在 caption 写明“mean of 10 best
   runs”，避免被理解为单次训练准确率。
