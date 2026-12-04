# Native timestamp-paced replay: CPU timing smoke test

[简体中文](#中文)

A software-only pilot replayed the first 12 overlapping 2 s windows of one DVS Gesture **training** recording at 1× recorded speed. Frozen SNN and ReLU models each ran twice on one CPU thread after warm-up (SNN → ReLU → ReLU → SNN). Each run replayed 109,275 events in 2,741 batches. A separate producer released predecoded event batches by their native timestamps with up to 1 ms batching; the worker built features online, and a separate receiver timestamped actual inference-result receipt. Each window input matched the reference unpaced replay, with zero queue drops.

| Model | Repeated-run medians: scheduled output-trigger release to receipt | Largest observed output latency | Outputs received within 25 ms |
| --- | ---: | ---: | ---: |
| SNN | 7.82–9.73 ms | 14.35 ms | 24/24 |
| ReLU | 4.93–6.32 ms | 8.95 ms | 24/24 |

One ReLU run had a 45.86 ms wait for a raw event batch before the first output window closed. It did not cause a late output in this run. Input-queue waits and output latency therefore need to be logged separately. The cause of that single spike was not isolated.

The 48 receipts are repeated observations of 12 windows from **one** recording, not independent samples. The interval begins at the *scheduled replay trigger*, not gesture onset, and excludes raw-file decoding and physical sensor/driver capture. The 25 ms threshold is a screening budget, not an application requirement. No claims about accuracy, energy, tail percentiles, or live hardware follow from this pilot. Only aggregates are provided.

## 中文

使用 DVS Gesture 的一段**训练录制**，把前 12 个重叠的 2 秒窗口按原始时间戳以 1× 速率进行软件回放。冻结的 SNN 和 ReLU 在单线程 CPU 上各运行两次，顺序为 SNN → ReLU → ReLU → SNN。每轮回放 109,275 个事件，共 2,741 批；生产进程按时间戳释放预解析事件，工作进程在线构建特征，独立接收进程记录拿到结果的时刻。输入与非定速回放一致，队列未丢弃事件批次。

从计划触发时刻到收到输出，SNN 两轮的中位数为 7.82–9.73 ms，最长 14.35 ms；ReLU 为 4.93–6.32 ms，最长 8.95 ms。两种模型各有 24/24 次输出在 25 ms 内收到。一次 ReLU 回放中的事件批次等待了 45.86 ms，发生在首个窗口输出前，并未让分类输出超时。输入积压和分类延迟应分别记录；尖峰成因尚未确定。

48 次接收是同一录制中 12 个重叠窗口的重复观察，不是独立样本。计时起点不是手势开始，不含原始文件解码或真实传感器采集。25 ms 是筛查阈值，不是应用要求。不据此推断准确率、功耗、尾部延迟或实机表现。这里只提供汇总结果。
