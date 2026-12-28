# Short-prefix event recognition: receiver-budget diagnostics (2026-12-28)

This progress snapshot extends the earlier fixed-clock loss and paced replay experiments. It reports aggregate results of retrospective DVS128 Gesture experiments, not a new SNN accelerator or an independent prospective test.

## Protocol

- Input: recorded events (time, position, polarity); known gesture onset. Separate ON/OFF counts on a 32 x 32 grid. Twenty bins within the fixed observation window H; no label-dependent stopping. Models include fully connected SNN, sum-first Count-ReLU (CSV name `relu`), Leaky-ReLU, GRU and a spatial Count-CNN.
- Classification: 1,464 intervals, 29 historical participants, five participant-grouped outer folds, three seeds (11/22/33). All participants have appeared in past development; these folds are retrospective grouped evaluation, not a new unseen cohort. Full results average participant/seed groups, not individual receipt counts as independent observations.
- Timing: 319 fixed participant/class-stratified intervals, H=20/100 ms, five models, three seeds, two pacing modes, total 19,140 actual receiver receipts. Within each paired condition, input, model and prediction were unchanged. Ordinary sleep and high-resolution waitable-timer releases were interleaved on one Windows CPU host. No absent receipts and zero paired prediction disagreements (9,570 pairs).
- Let D be the absolute deadline after onset, B=D-H the remaining receiver budget, and L the actual label-receipt time. C = correct and on time; W = wrong and on time; T = returned late regardless of correctness; U = absent. A is eventual accuracy, Q = proportion of correct outputs received on time. Within each participant/seed group, C=A*Q (Q=0 if A=0). The symmetric paired decomposition of delta C into accuracy and conditional-timeliness terms is exact algebra, not causal attribution. Average the decomposition within groups; do not multiply separately averaged A and Q.
- Budget thresholds are diagnostic sweeps of fixed recorded receipts; they are not application-certified deadlines. In the historical absolute-deadline sweep, H>D is infeasible and must not be scored as a model failure.

## Findings

| H=20 ms, B=5 ms | Count-CNN | Count-ReLU | SNN |
|---|---:|---:|---:|
| High-resolution pacing, timely correct | 59.87% | 47.96% | 48.07% |
| Ordinary sleep, timely correct | 12.54% | 16.82% | 11.49% |

1. **Timing changes the ranking even with identical predictions.** Count-CNN exceeds Count-ReLU under high-resolution pacing and falls behind under ordinary sleep. Bin-release lag p95 is 0.624 vs 21.615 ms respectively. This is a host-software comparison, not a sensor-to-decision measurement or intrinsic hardware advantage. An earlier sub-ms crossover did not reproduce at the same threshold across sessions.
2. **A stronger spatial baseline changes the interpretation.** The 262,330-parameter spatial Count-CNN reaches 62.10% / 65.82% participant-macro accuracy at H=20/100 ms; the FC SNN reaches 51.41% / 56.58%. Gains are +10.69/+9.24 percentage points (29/29 and 27/29 participants positive). Parameter matching does not match operation cost. The temporal CNN stopped at a predeclared feasibility limit; it was not evaluated on outer folds.
3. **Scaling is a conditional effect, not a new adaptive method.** Fixed gain 1 to 32 raises FC SNN accuracy from 45.18% to 51.41% (20 ms) and 51.75% to 56.58% (100 ms). Zero-spike output counts fall from 550 to 18 and 67 to 0 among 4,392 seed-interval observations each. Other model families do not uniformly improve; all fold gains hit the cap. Intermediate gain tests cover only one fold and seed. Time reversal can change SNN labels in both correctness directions, while sum-first spatial representations are order-invariant; this does not prove temporal order is necessary for the task.

## Data and quick check

| File | Content |
|---|---|
| `historical_budget.csv` | Earlier recorded-receipt budget and absolute-deadline sweep (R4, retrospective re-thresholding) |
| `historical_decomposition.csv` | Aggregate paired SNN-minus-baseline decomposition (percentage points) |
| `interleaved_budget.csv` | New paired pacing experiment endpoints plus separately labeled earlier high-resolution comparison |
| `interleaved_latency.csv` | Actual receipt-minus-H latency, final release lag and post-release latency quantiles; quantiles must not be added |
| `pacer_decomposition.csv` | Paired high-resolution minus ordinary-sleep contrast in percentage points |
| `bin_release.csv` | Release-lag distributions and counts by pacer |
| `classification.csv` | Aggregate classification, reversal and activity results; joint_gain=32, joint_nogain=1, joint_gain8/16 single fold/seed |
| `classification_pairs.csv` | Paired accuracy differences and aggregate participant sign counts |

From the repository root: `python -B event_snn_20261110/receiver_budget_20261228/verify_aggregates.py`. The standard-library check validates aggregate arithmetic, endpoint monotonicity, paired contrasts and the main numeric findings. It does not rerun training or timing. The raw recordings, input tensors, participant-level records, weights, logs, internal paper and meeting slides are not included. No live camera, continuous-stream false-alarm rate, independent new participant validation, energy measurement or hardware latency claim is made.

## 中文

本次更新的重点不是宣称 SNN 更快，而是把**观察时间 H、接收端剩余预算 B、最终准确率与按时正确率**分开。29 名既有被试的五折回顾性结果表明，强空间 CNN 基线的准确率高于全连接 SNN；19,140 条实际软件接收记录中，仅修改同一主机的回放定时方式，就在预测类别完全不变的情况下改变模型按时正确率排名。固定增益能缓解 SNN 短窗静默，但并不是自适应增益创新，也不能推广到所有模型。具体亚毫秒交叉阈值未跨会话稳定复现。下一步：独立新被试、真实连续流、跨主机重复与硬件测量。仅发布聚合结果和校验程序，不发布未投稿论文、内部课件、原始数据或模型权重。
