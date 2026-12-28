# stage4_mnist_20261130 — Stage4 二值 SNN 网格搜索（MNIST）

本目录是 2026-11-30 ~ 12-01 的 Stage4 二值脉冲神经网络网格搜索记录：**T × vth × epoch
共 60 组，每组独立训练 10 次，合计 600 次 run**；每次取该 run 内最高的 test acc，再对
10 次求均值 ± 样本标准差（error bar）。目录名沿用本仓库 `<主题>_<日期>` 的命名方式。

## 目录

| 路径 | 内容 |
|---|---|
| `grid_search/` | **本轮 600 次实验的完整记录**：网格脚本、结果 CSV、日志（本地）、图。详见 [`grid_search/README.md`](grid_search/README.md) |
| `grid_search/figures/` | `fig1`–`fig4` 总览、`per_config/` 60 组各自的误差棒曲线、`template/` 三张中文模板图 |
| `legacy/cuda_stage4/` | Stage4 的 60 个原始单次运行脚本（一个 (T, vth, epoch) 一个），**未修改** |
| `legacy/stage_scripts/` | 早期 stage 脚本（stage2 / stage3 / stage4 / train / binary_train 等） |
| `legacy/single_run_plots/` | 早期**单次运行**的 Loss/Acc 曲线图（记录“之前的过程”） |
| `weights/` | Stage4 单次 run 的权重压缩包 `stage4_weight.zip`（60 个 `*_best_cuda.pt`，43.5 MB） |
| `reproduction/` | 对仓库中“学生第一轮”（DVS128 Gesture，SNN seed 11）的复现记录与指标 |
| `requirements.txt` | torch / torchvision / numpy / matplotlib |

## 主要结果

- **最佳：T=6 / vth=1.0 / epoch=8 → 83.98 ± 2.73%**（max 87.22，min 79.75，median 84.58）。
- 单次最高 90.02%（T=6 / vth=1.0 / epoch=16），但同组均值只有 63.88 ± 21.92，10 次最低 27.77。
- `vth ≥ 1.5` 在 T=4/6 上全部崩到 13–16%（脉冲过稀）；epoch 也不单调（例如 T=6/vth=0.1 的
  epoch=2/4/8/16 为 73.25 / 32.35 / 81.62 / 80.21）。
- 训练随机性很大；同一个 seed 也**不保证逐位复现**（`cudnn.benchmark` 会换卷积算法）。
- 完整 60 组见 [`grid_search/results/summary.csv`](grid_search/results/summary.csv)，
  过程与指标定义见 [`grid_search/README.md`](grid_search/README.md)。

## 复现

在本目录下执行（MNIST 放到 `stage4_mnist_20261130/data/`，缺失时脚本会自动下载）：

```powershell
python -m pip install -r requirements.txt

# 单组：T=6, vth=1.0, epoch=8，跑 10 次
python grid_search/run_grid.py --T 6 --vth 1.0 --epochs 8 --runs 10

# 全量 60 组 × 10 次（8 分片；先设置 $env:SHARDS="8"）
python grid_search/run_all.py
```

完整的运行方式、文件说明和已知限制见 [`grid_search/README.md`](grid_search/README.md)。

## 没包含的东西（按仓库约定）

- 数据：MNIST 需自行下载（`data/` 被 `.gitignore` 忽略）；DVS128 Gesture 见仓库的
  `event_snn_20261110/docs/GESTURE_PROTOCOL.md`。
- 权重：Stage4 的 60 个单次 run 权重打包在 `weights/stage4_weight.zip`；**这 600 次网格搜索没有保存权重**（运行脚本不存权重）。
- 这 600 次只记录了 **test acc**，没有记录 train/test loss 和 train acc；早期单次脚本的
  Loss/Acc 图在 `legacy/single_run_plots/` 里。详见 `grid_search/README.md` 第 7 节。
- `grid_search/results/logs/` 的原始控制台日志未提交（仓库 `.gitignore` 忽略 `logs/`），
  所有逐 epoch 数据已保存在 `grid_search/results/epoch_acc.csv`。

## 复现记录（老师仓库的“学生第一轮”）

见 [`reproduction/event-camera-snn_seed11.md`](reproduction/event-camera-snn_seed11.md)：

- 三个无数据自检全部通过（mask/clock、receiver-budget 汇总、scientific invariants）。
- DVS128 Gesture、SNN seed 11、200 epochs：干净输入（retention=1.0, bins=20, mode=fixed）
  复现 **212/288 = 73.61%**，balanced **72.54%**，selected epoch **12**；
  仓库存档为 205/288 = 71.18%，balanced 70.45%，epoch 5（仓库文档说明不保证每台机器完全一致）。
- 环境差异：仓库原环境为 Python 3.9 + torch 1.12.0，本次为 Python 3.14.6 +
  torch 2.11.0+cu128。
