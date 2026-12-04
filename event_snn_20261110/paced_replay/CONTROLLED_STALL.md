# Equal ingress pauses can delay different decisions

[简体中文](#中文) · [Paced replay baseline](README.md)

On the same single DVS Gesture training recording as the baseline, a producer replayed events at 1× speed and an independent receiver recorded each actual result receipt. The frozen SNN and ReLU each ran twice per condition, with 12 overlapping decision windows per run. A scheduled 30 ms ingress-processing pause was placed either before or across a prespecified interior trigger. Offsets below are relative to that trigger; actual blocked waits were verified from the trace.

| Condition | Pause relative to target | Target receipt latency, SNN | Target receipt latency, ReLU | Total outputs later than 25 ms |
| --- | --- | ---: | ---: | ---: |
| Quiet | None | 5.53–10.21 ms | 3.52–4.76 ms | 0/48 |
| Early | −60 to −30 ms | 10.88–11.23 ms | 2.59–5.04 ms | 4/48 |
| Overlap | −5 to +25 ms | 30.43–36.56 ms | 32.52–33.04 ms | 4/48 |

The early pause made the preceding window late in all four repeats; the overlap pause made the target window late in all four. All 144 scheduled outputs were received, no event batches were dropped, and every model's input and predicted class matched across conditions. Under overlap, the target input became ready 26.75–28.24 ms after its planned trigger, already past the 25 ms screening budget before inference began.

The same aggregate late count thus hid which decision missed its budget. This is an artificial, lossless pause in a single-recording CPU replay, not a measured camera stall, deployment deadline, model accuracy comparison, or estimate of population reliability. Only aggregates are released.

## 中文

在基线使用的同一段 DVS Gesture 训练录制上按原始时间戳 1× 回放。SNN 和 ReLU 参数冻结，每种条件各跑两次，每轮 12 个重叠决策窗口，独立接收进程记录实际输出到达。对预先选定的中间窗口，安排同样 30 ms 的输入处理暂停，分别置于触发前（−60 至 −30 ms）和跨过触发时刻（−5 至 +25 ms）。

基线、提前、跨触发三组超过 25 ms 的输出分别是 0/48、4/48、4/48。提前时超时的是前一个窗口，跨触发时超时的是目标窗口。跨触发时 SNN 目标输出耗时 30.43–36.56 ms，ReLU 为 32.52–33.04 ms；两种模型的输入在触发后 26.75–28.24 ms 才准备好。144 次计划输出均最终收到，没有事件丢弃；同一模型的输入与分类结果不变。

总超时数相同，不代表错过的是同一次决策。这是单段训练录制、CPU 软件重放、人工暂停的诊断实验，不是相机实测或应用级验证。这里只发布汇总。
