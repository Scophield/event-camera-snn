# Running the experiments / 运行指南

## 1. Fast check / 下载后先跑

Open a terminal in the repository root. Python 3.9 was used for the original runs. This first check uses only the standard library, with no GPU, dataset or model weights.

下载 ZIP 并解压，或者运行 `git clone https://github.com/Scophield/event-camera-snn.git`。在仓库根目录打开终端，先跑下面的自检，不需要 GPU、数据集或权重：

```sh
python -B gesture_fixed_clock_mask_audit_20261127/mask_clock_selftest.py
```

Expected / 预期：`"status": "pass"`，512 个合成配对用例及 3 个边界用例通过。这不是手势分类准确率。

## 2. View existing results / 查看已有结果

- N-MNIST：[figures / 图](event_snn_20261110/figures/)、[summary CSV / 汇总表](event_snn_20261110/results/aggregate/summary_cells.csv)。
- DVS128 Gesture：[figures / 图](event_snn_20261110/gesture/figures/)、[summary CSV / 汇总表](event_snn_20261110/gesture/results/aggregate/summary_cells.csv)。
- Fixed-clock loss pilot / 断流对照：[event-count figure / 事件计数图](gesture_train_matched_loss_20261127/matched_input_qa.pdf)、[model-output figure / 模型输出图](gesture_train_matched_loss_20261127/paired_logit_diagnostic.pdf)。You can redraw the model-output figure with the included logits; install NumPy and ReportLab, then run `python -B gesture_train_matched_loss_20261127/render_prediction_qa.py` from the root. It replaces that PDF in your working copy. This redraws saved outputs, not the original inference.

## 3. Baseline training and evaluation / 重跑基础模型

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
