# DVS128 Gesture fixed-clock loss pilot / 手势断流对照

This diagnostic compares scattered event loss and a 250 ms contiguous gap at equal retained counts, on 12 overlapping windows from one training recording. The observation clock is fixed. These are not 12 independent samples.

同一段训练录制的 12 个重叠窗口中，等量随机丢失与 250 ms 连续断流产生了不同的时间分布。两种固定参数的模型均未改变预测类别；未读取标签，也未测量实际设备延迟。

- [Event counts / 事件计数图](matched_input_qa.pdf)
- [Model-output diagnostics / 模型输出图](paired_logit_diagnostic.pdf)
- [Running guide / 运行指南](../RUNNING.md)

The original inference cannot be rerun from this snapshot alone. The raw recording, intermediate tensors, original run records and model weights are not included.
