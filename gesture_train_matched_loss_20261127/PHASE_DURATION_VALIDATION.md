# Gap timing and duration sensitivity / 断流时点与时长敏感性

An exploratory extension of [labeled fixed-clock replay](LABELED_VALIDATION.md), on the **same** 155 known-onset validation clips from 13 recordings and three participants held out from training. Two frozen models received the same inputs. We used the first 2 s at 50 ms/bin, gap starts of 0, 750 and 1500 ms, and durations of 100 and 250 ms. In each clip/condition, 16 fresh uniformly scattered deletion masks removed exactly as many events as its continuous gap. The random draws used count-domain sampling without replacement (multivariate hypergeometric). Clean argmax and original 1500/250 ms gap correctness were replayed as checks. No final-test data were opened.

| Gap start (ms) | Duration (ms) | SNN gap − scatter (pp) | ReLU gap − scatter (pp) |
| ---: | ---: | ---: | ---: |
| 0 | 100 | -0.56 | 0.65 |
| 0 | 250 | -0.97 | -1.29 |
| 750 | 100 | 0.52 | 0.00 |
| 750 | 250 | -3.10 | -3.23 |
| 1500 | 100 | -0.40 | 0.00 |
| 1500 | 250 | 1.33 | 1.29 |

Entries are empirical clip-weighted accuracy contrasts, not confidence intervals. Both models show lower accuracy relative to the matched scattered control at 750/250 ms and higher accuracy at 1500/250 ms. Gap–scatter decisions disagree more often than two scattered masks in all six conditions for both models here. No general robustness ranking, causal isolation of timing, or device-level outage claim follows: event loss fractions can differ across phases and only three participants contributed. Mask draws and clips are not independent participants.

See [aggregate CSV](PHASE_DURATION_AGGREGATE.csv). Fractional scatter correct counts are means across masks, not counts from one run. The four disagreement columns are fractions; scatter–scatter averages over distinct pairs of masks within each clip, then clips. Checkpoints, raw events, per-participant outputs and inputs are not provided.

**中文。** 同一批 155 个验证片段、3 位参与者，两种已冻结模型。比较 3 个起点 × 2 个时长；对每个片段和条件，连续断流与 16 个随机散点掩码删除等量事件。起点为 750 ms、断流 250 ms，两模型都比散点对照低约 3 个百分点；起点移到 1500 ms，则都高约 1.3 个百分点。不同时点实际丢失比例可不同，不能据此归因于时点本身，也不支持某个模型普遍更稳健。尚未使用最终测试集，不是实测相机断流。CSV 仅含聚合结果。
