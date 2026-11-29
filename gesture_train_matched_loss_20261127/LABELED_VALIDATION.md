# Equal-count event loss on labeled gesture prefixes / 有标签手势断流对照

This exploratory replay uses 155 labeled 2 s prefixes from 13 recordings and **three independent validation participants**. The original frozen train/validation split is unchanged; the official final test was not read or scored. The analysis rules were fixed before this replay. The annotation establishes the onset; this is not continuous detection. Prefixes shorter than 2 s and prefixes overlapping a different label are excluded (one overlap excluded on this split).

The two frozen models used 40 fixed 50 ms bins and the same clip inputs. We removed a contiguous 250 ms segment at 1.50–1.75 s after onset, or exactly the same number of events by uniform random deletion without replacement within the same 2 s prefix (one seeded draw per clip; seed sequence 20261129 plus frozen baseline sample index). Retention was 80.43–96.06%, with no zero-deletion cases. All clean input count tensors and top-class predictions matched their archived counterparts exactly. The earlier [unlabeled training-recording pilot](MULTI_RECORDING_PILOT.md) is separate and excluded from these totals.

| Frozen model | Clean correct | Scattered correct | Gap correct | Gap only correct | Scattered only correct | Different predicted classes, gap vs scattered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SNN | 102/155 (65.81%) | 103/155 (66.45%) | 105/155 (67.74%) | 5 | 3 | 9 |
| ReLU | 104/155 (67.10%) | 104/155 (67.10%) | 106/155 (68.39%) | 2 | 0 | 2 |

For both models, the net gap-minus-scattered difference was +2/155 (+1.29 percentage points). For each model, the net accuracy difference came from just one of the three participants; the other two tied. The within-clip true-class margin is the true-class logit minus the maximum other logit. The pooled median of its paired gap-minus-scattered difference was −0.03277 for SNN and +0.02979 for ReLU. The median was negative in two of three participants for each model. Do not compare absolute logits across the two networks or treat the 155 clips as independently sampled people.

**Interpretation:** Under this one known-onset setting, a continuous gap changed some decisions even when it removed exactly as many events as the scattered control. It did not lower aggregate accuracy relative to that control. This is not evidence that gaps help, that either model is generally robust, or that actual camera or transport outages behave this way. There are no physical outage, latency, camera-motion, power, or final-test results here.

**中文。** 本次用 3 位验证参与者、13 段录制中的 155 段有标签手势前缀。手势开始后的前 2 秒固定分成 40 个 50 ms 时间格，比较连续丢失 250 ms 与等量随机删事件，不改模型或测试集。SNN 的连续断流和随机删除在 9 段上预测不同，ReLU 为 2 段。连续断流在两种模型上都净多判对 2 段，但各自的净差都只来自 1 位参与者，不能据此说断流改善精度。原始事件、模型权重及逐参与者或逐样本数据不包含在仓库中。
