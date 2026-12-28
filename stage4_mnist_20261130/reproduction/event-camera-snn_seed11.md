# 复现记录：Scophield/event-camera-snn（学生第一轮）

- 复现时间：2026-12-28
- 仓库来源：https://github.com/Scophield/event-camera-snn （main 分支，2026-12-28 下载）
- 本地位置：`event-camera-snn/event-camera-snn-main/`

## 环境

| 项目 | 值 |
|---|---|
| 设备 | Windows 11，RTX 5070 Ti Laptop 12 GB |
| Python | 3.14.6 |
| PyTorch | 2.11.0+cu128 |
| CUDA | 12.8 |
| numpy | 2.5.2 |

仓库 `RUNNING.md` 写的是原始运行环境 Python 3.9 + PyTorch 1.12.0。本次用现有新环境跑，
**未修改仓库任何代码**。因为 torch ≥ 2.6 的 `torch.load` 默认 `weights_only=True`，而仓库
checkpoint 里带 numpy RNG 状态，评估前设置了：

```powershell
$env:TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD = "1"
```

## 数据

- 原始包 `DvsGesture.tar.gz`：2,938,955,106 字节，MD5 `8a5c71fb11e24e5ca5b11866ca6c00a1`，
  与 `docs/GESTURE_PROTOCOL.md` 一致。
- 按 `gesture_prepare.py` + `gesture_pack.py` 处理后（与协议一致）：
  - train 1020 段 / 373,449,127 事件
  - val 156 段 / 52,544,420 事件
  - test 288 段 / 118,206,899 事件
  - train 每 20-bin 单元均值 8.9386375756
  - `READY.json`: `{"status": "completed", "train": 1020, "val": 156, "test": 288}`

## 自检（无数据/无需 GPU 的部分）

| 脚本 | 结果 |
|---|---|
| `gesture_fixed_clock_mask_audit_20261127/mask_clock_selftest.py` | `"status": "pass"`，`paired_synthetic_cases=512` |
| `event_snn_20261110/receiver_budget_20261228/verify_aggregates.py` | `PASS: 368 historical + 196 paced endpoints; 346 paired decompositions; 98 classification rows.` |
| `event_snn_20261110/test_scientific_invariants.py` | `"status": "passed"` |

## 学生第一轮：DVS128 Gesture，SNN seed 11

在 `event_snn_20261110/` 下执行：

```powershell
python gesture_experiment.py train --model snn --run snn_seed11 --seed 11 --epochs 200 --device cuda --threads 1 --batch 64
python gesture_experiment.py thin --split test --retention 0.5
python gesture_experiment.py thin --split test --retention 0.25
python gesture_experiment.py evaluate --model snn --run snn_seed11 --seed 11 --split test --device cuda --threads 1 --batch 64
```

- 训练：200 epoch，用时 196.6 s，参数 263,563；val 最优 **0.6923（epoch 12）**。
- 评估：3 个 retention × 5 个 bins × 6 个 mode = 90 条，写到
  `gesture/results/snn_seed11/evaluation/metrics.json`（同时每个组合存了 npz）。

### 干净输入（retention=1.0, bins=20, mode=fixed）对照

| | 本次复现 | 仓库存档（raw_cells.csv） |
|---|---|---|
| correct | **212 / 288** | 205 / 288 |
| accuracy | **73.61%** | 71.18% |
| balanced accuracy | **72.54%** | 70.45% |
| selected epoch | **12** | 5 |

结论：**数量级/水平一致，但不是逐位复现**（选中的 epoch 和准确率都不同）。仓库
`RUNNING.md` 已声明这是 “historical reference, not a guaranteed exact match on every
machine”；可能原因包括 PyTorch 1.12→2.11、Python 3.9→3.14、CUDA/显卡不同。按仓库要求，
没有用三种 seed 的平均值验收，也没有根据测试集回调查参。

### 未做（超出“学生第一轮”）

- N-MNIST 基线（`reproduce.ps1`，SNN + ANN）与 CNN 基线。
- `run_gesture.py` 整套（3 seeds × SNN/ANN）。
- 其余目录（fixed-clock loss、paced replay、receiver budget 等）只做了自检，没有重训。

## 产物位置

- 仓库解压：`event-camera-snn/event-camera-snn-main/`
- 训练结果：`event_snn_20261110/gesture/results/snn_seed11/`（`run.json`、`history.json`、
  `best.pt`、`last.pt`、`evaluation/`）
- 数据：`event_snn_20261110/data/dvsgesture/`（raw / framed / processed）
- 自检输出：`event_snn_20261110/results/scientific_invariants.json` 等
