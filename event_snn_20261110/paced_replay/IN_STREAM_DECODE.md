# Incremental AEDAT decode during timestamp-paced CPU replay

The earlier [paced replay](README.md) decoded the archive before timing. This diagnostic reads and decodes the archive during replay, then measures time from the scheduled decision boundary until a separate process receives the result. It repeats the same 12 windows from one archived training recording.

- Initial run, 128-entry queue: the first SNN arm emitted all 12 receipts but dropped 18 of 2,741 event batches at queue admission. The run failed the completeness check. A receipt alone did not establish input integrity.
- Separate diagnostic, 512-entry queue: four runs (two SNN, two ReLU) each admitted 2,741 batches covering 109,275 events with no admission drops. All 48 input-feature hashes and predicted labels matched the predecoded reference.
- 47/48 receipts met a 25 ms budget and 48/48 met 50 ms. The slowest receipt took 26.32 ms, including 11.93 ms between inference completion and receipt.

This is software archive replay, not live sensor timing. The repeated windows are not independent; the runs do not isolate queue capacity or establish a latency guarantee or model advantage.

## 中文

上一次在计时前就解码了存档。这次边回放边读取和解码，从计划判决时刻一直测到独立进程收到结果；四次运行用的是同一条训练录制中的 12 个窗口。

- 首次用 128 项队列：第一轮 SNN 虽然收齐 12 个结果，但有 18/2,741 个事件批次未入队，输入完整性检查未通过。
- 另做 512 项队列诊断：SNN 和 ReLU 各跑两次，每次完整接收 2,741 批、109,275 个事件；48 个输入特征的校验值和预测标签均与预解码参考一致。
- 47/48 个结果在 25 ms 内收到，48/48 个在 50 ms 内收到。最慢的一次是 26.32 ms，其中推理结束到接收结果花了 11.93 ms。

这是存档的软件回放。同一批窗口被重复使用，结果不用于推断实际相机延迟、队列容量的单独影响，或任一模型的优势。
