# Fixed-clock loss: three additional recordings / 固定时钟断流：新增三段录制

The [original pilot](README.md) was reproduced with exact input-count agreement and then extended to three additional recordings, one per training participant, under the same fluorescent lighting condition. The 36 new windows (12 overlapping windows per recording) start at the beginning of each recording. They were not selected or scored using gesture labels.

The two frozen prefix models received the same 2 s windows at the same 50 ms bin boundaries and cutoffs. A contiguous 250 ms gap removed events 500–250 ms before each cutoff. Random deletion without replacement removed exactly the same number of events from that window, preserving timestamps of surviving events. The retained fraction was 84.71–89.41%. The original recording was used only as a regression check and is excluded from this table.

| Model | Scattered: changed top class vs clean | Gap: changed top class vs clean | Scattered: median absolute logit change | Gap: median absolute logit change |
| --- | ---: | ---: | ---: | ---: |
| SNN | 0/36 | 0/36 | 0.086 | 0.170 |
| ReLU | 0/36 | 0/36 | 0.669 | 0.622 |

Logit change is the median across windows of the mean absolute difference over the 11 scores. Compare loss patterns **within** a model, not raw logit magnitudes between models. Windows within each recording overlap; 36 windows are not 36 independent observations.

新增三段训练录制，共 36 个重叠窗口。两种丢失方式保留的事件数逐窗口一致，两种模型的最高分预测类别均未变化；SNN 的分数扰动中位数在连续断流下更大，ReLU 的结果没有显示同样的方向。由于窗口从录制开头取、没有用手势标签，本轮不能判断真实手势识别准确率、误触发率或实时延迟，也不支持声称模型对断流普遍稳健。

Next: assess annotated gesture prefixes on a separate validation split with frozen models and fixed cutoffs; distinguish correct recognition from simply preserving a predicted class. Keep the final test set untouched for this exploratory step. Only aggregate results are included here; raw streams, weights, and per-recording outputs are not included.
