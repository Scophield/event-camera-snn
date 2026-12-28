# Running the experiments / 运行指南

## 1. Fast check / 下载后先跑

Open a terminal in the repository root. Python 3.9 was used for the original runs. This first check uses only the standard library, with no GPU, dataset or model weights.

下载 ZIP 并解压，或者运行 `git clone https://github.com/Scophield/event-camera-snn.git`。在仓库根目录打开终端，先跑下面的自检，不需要 GPU、数据集或权重：

```sh
python -B gesture_fixed_clock_mask_audit_20261127/mask_clock_selftest.py
```

Expected / 预期：`"status": "pass"`，512 个合成配对用例及 3 个边界用例通过。这不是手势分类准确率。

## Receiver-budget aggregate check / 时间预算汇总结果自检

View the [2026-12-28 protocol and findings](event_snn_20261110/receiver_budget_20261228/README.md). No data or weights needed for the arithmetic check; it does not repeat the measurements.

查看最新协议、科学发现及汇总表，并执行以下仅依赖 Python 标准库的自检（不是重做实验）：

```sh
python -B event_snn_20261110/receiver_budget_20261228/verify_aggregates.py
```

## 2. View existing results / 查看已有结果

- N-MNIST：[figures / 图](event_snn_20261110/figures/)、[summary CSV / 汇总表](event_snn_20261110/results/aggregate/summary_cells.csv)。
- DVS128 Gesture：[figures / 图](event_snn_20261110/gesture/figures/)、[summary CSV / 汇总表](event_snn_20261110/gesture/results/aggregate/summary_cells.csv)。
- Fixed-clock loss pilot / 断流对照：[event-count figure / 事件计数图](gesture_train_matched_loss_20261127/matched_input_qa.pdf)、[model-output figure / 模型输出图](gesture_train_matched_loss_20261127/paired_logit_diagnostic.pdf)。You can redraw the model-output figure with the included logits; install NumPy and ReportLab, then run `python -B gesture_train_matched_loss_20261127/render_prediction_qa.py` from the root. It replaces that PDF in your working copy. This redraws saved outputs, not the original inference.

## 3. Student first run: one DVS128 Gesture model / 学生第一轮：只复现一个模型

Prepare and pack the official DVS128 Gesture data and check CUDA as described below. Then, from `event_snn_20261110/`, run only the SNN with seed 11. The two `thin` steps are required by this version of the evaluator, which runs all three retention levels even though the first comparison only uses the clean result. They do not change the clean data or retrain the model.

先按下节准备官方 DVS128 Gesture 数据并确认 CUDA 可用，然后进入 `event_snn_20261110/` 执行以下命令。只训练 seed 11 的 SNN，不需要运行整套 `run_gesture.py`。当前评估脚本固定遍历三个保留率，因此需要先生成两份丢事件测试输入；它们不会更改干净数据，也不会重新训练模型。

```sh
python gesture_experiment.py train --model snn --run snn_seed11 --seed 11 --epochs 200 --device cuda --threads 1 --batch 64
python gesture_experiment.py thin --split test --retention 0.5
python gesture_experiment.py thin --split test --retention 0.25
python gesture_experiment.py evaluate --model snn --run snn_seed11 --seed 11 --split test --device cuda --threads 1 --batch 64
```

Compare the clean entry (`retention=1.0`, `bins=20`, `mode=fixed`) in `gesture/results/snn_seed11/evaluation/metrics.json` with the [archived fixed20 row](https://github.com/Scophield/event-camera-snn/blob/bb50a3dfb0db8a22d4f0a5d35e378b213960f9ac/event_snn_20261110/gesture/results/aggregate/raw_cells.csv#L38): **205/288 correct (71.18%), balanced accuracy 70.45%, selected epoch 5**. The 200 epochs are the training budget; epoch 5 was selected by validation in the original run. This is a historical reference, not a guaranteed exact match on every machine.

第一次只对照上面这一行。记录正确数、准确率、平衡准确率、选中的 epoch，以及环境和命令；不要用三种随机种子的平均值来验收，也不要根据测试结果回调参数。

## 4. Baseline training and evaluation / 重跑基础模型

Use an isolated Python 3.9 environment. From the repository root, run `python -m pip install -r event_snn_20261110/requirements-observed.txt`. The batch training wrappers require a CUDA-enabled PyTorch 1.12.0 build and a compatible NVIDIA driver; confirm `torch.cuda.is_available()` before using them. The smoke test below uses synthetic inputs and needs NumPy and PyTorch, but no dataset or GPU.

```sh
cd event_snn_20261110
python -B test_scientific_invariants.py
```

Expected / 预期：`"status": "passed"` in `results/scientific_invariants.json`.

- **N-MNIST:** In PowerShell, from `event_snn_20261110/`, create the log directory with `New-Item -ItemType Directory -Force logs | Out-Null` and run `./reproduce.ps1 -Python (Get-Command python).Source`. The script downloads, checks, prepares, trains and evaluates the core SNN and ANN. Use `python run_cnn.py --dataset nmnist` separately for the spatial count-CNN baseline.
- **DVS128 Gesture:** Follow the [data protocol / 数据准备说明](event_snn_20261110/docs/GESTURE_PROTOCOL.md) to obtain and check the official archive, then extract it locally. From `event_snn_20261110/`, assuming the extracted folder is at `data/dvsgesture/raw/DvsGesture`:

```sh
python gesture_prepare.py --raw data/dvsgesture/raw/DvsGesture --out data/dvsgesture/framed
python gesture_pack.py --source data/dvsgesture/framed --out data/dvsgesture/processed
python run_gesture.py
python run_cnn.py --dataset gesture
```

Full retraining is separate from the quick checks and has not been rerun from a fresh clone for this release. 完整训练不是上面的轻量自检。这次发布没有从全新克隆重跑全套训练。连续断流对照没有发布原始录制、运行记录、输入张量或模型权重，因此该部分可以查阅结果，但无法仅靠本仓库端到端重跑。
