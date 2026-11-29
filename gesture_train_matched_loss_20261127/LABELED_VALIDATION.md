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

## Repeated scattered deletion / 多次随机对照

To measure how much the single scattered mask mattered, a follow-up held the same clips, checkpoints and gap fixed and drew 64 independent scattered masks per clip. For each mask, the removed counts were drawn without replacement from the verified additive event-count cells using a multivariate hypergeometric sampler; each draw removed exactly as many events as the gap. The gap zeros bins 30–34 (zero-based). Both frozen models received the same masks; archived clean decisions and the earlier gap correct totals were reproduced. This uses the same three people, not a new cohort or final-test run.

| Frozen model | Expected correct, scattered | Correct, gap | Gap vs random scatter: different prediction | Two independent scatter masks: different prediction |
| --- | ---: | ---: | ---: | ---: |
| SNN | 102.984/155 | 105/155 | 5.72% | 0.21% |
| ReLU | 104.016/155 | 106/155 | 1.28% | 0.020% |

Disagreement averages equally across clips. For the scatter–scatter column, the probability is estimated from all distinct pairs of the 64 seeded predictions within each clip. Gap minus expected scattered accuracy is +1.30 percentage points (SNN) and +1.28 points (ReLU); gap accuracy exceeds expected scattered accuracy in only one of the three participants for each model. The median within-clip gap-minus-mean-scattered true-class margin was −0.02671 for SNN and +0.02742 for ReLU. The worst-case Monte Carlo standard error of expected scatter accuracy on these **fixed** clips is about 0.50 points; it does not measure between-participant uncertainty. The pooled disagreement contrast is larger than random-mask variability in this fixed replay but varies by participant; this is not evidence of a general accuracy benefit, model superiority, real camera outages, or deployment performance.

中文：在原来的 155 段手势上，每段重复 64 次等量随机删除。SNN 的连续断流与随机对照之间有 5.72% 的预测不一致，而两次随机删除之间是 0.21%；ReLU 分别为 1.28% 和 0.020%。所以原先的判决差异并非单次随机掩码碰巧造成；但两种模型的总体准确率仍没有因该断流下降，且只有三位验证参与者，不能外推到人群或真实设备。最终测试集未使用。
