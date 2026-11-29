# Equal-count deletion within early and late windows / 早晚窗口内的等量删除

This exploratory control follows the [phase × duration replay](PHASE_DURATION_VALIDATION.md) on the same 155 known-onset clips from 13 recordings and three training-held-out validation participants. We kept the frozen models, the 2 s input window, the two 250 ms candidate windows starting at 750 and 1500 ms, and the 50 ms bins. For each clip, K was the smaller of the event counts in the two candidate windows. We removed exactly K events from either window separately, using 32 uniform draws without replacement per window and shared masks across models. Events outside the selected window were unchanged. In these clips, the smaller window was fully deleted and the larger one only partially deleted; median K was 10.98% of the clip's events.

| Model | Early mean correct / 155 | Late mean correct / 155 | Late − early, clip-weighted (pp) | Late − early, participant-weighted (pp) |
| --- | ---: | ---: | ---: | ---: |
| SNN | 97.750 | 104.219 | +4.17 | +3.95 |
| ReLU | 99.000 | 106.000 | +4.52 | +4.21 |

Participant-weighted estimates average each participant's paired accuracy contrast equally. Means can be fractional because they include repeated masks; masks and clips are not independent participants. The clean predictions and previous full-gap correct totals were verified in replay. The direction persisted after equalizing the number of events removed, so the total deleted count alone does not explain the contrast in these clips. This is not a comparison of two full blackouts and does not separate timestamp from the motion/content in each window. No final-test data or live-camera outages were used.

**中文。** 同一个片段分别在 750 ms 和 1500 ms 起始的两个 250 ms 窗口内删去同样数量的事件。删去的数量取两窗口原始事件数中较小的一个，两个模型共用掩码。按 3 位验证参与者等权平均，晚段减早段的准确率差为 SNN +3.95、ReLU +4.21 个百分点。仅凭丢失总数不同不足以解释这组差异；其中一侧是部分删除，不能当作两次完全断流，也不能排除手势内容差异。没有使用最终测试集。
