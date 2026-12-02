# External N-Caltech101 check: retention and coarse-bin readout

[简体中文](#中文) · [Pooled contrast table](contrasts.csv) · [Original dataset, v1](https://doi.org/10.17632/cy6cvx3ryv.1)

This is a new event-camera corpus, separate from the earlier DVS128 replay. It records camera saccades over static images, **not new human gesture subjects**.

- **Design:** Five object categories, 290 train / 95 validation / 95 test recordings; the split was frozen before loading the selected recordings. Three training seeds and three method-paired thinning masks; those repeats are not additional independent recordings. The clean native-resolution SNN reached 88.07% mean balanced accuracy, above the prespecified 60% gate.
- **Primary comparison:** Five bins, 25% event retention, source-step normalization. The value is Integral-rate minus fixed readout balanced accuracy, in percentage points. For mask 0: clean +9.12, raw thinning −5.61, intact input attenuated by the same factor −5.96, thinning with known-retention gain correction +8.77. The paired correction-minus-raw change was +14.39 pp (conditional 95% interval +7.37 to +21.75). All three masks yielded a negative raw and positive corrected point estimate.
- **Scope:** With normalization by executed steps instead, the raw gap for mask 0 was +1.75 pp (interval −1.05 to +4.91); do not treat the negative raw gap as independent of readout. The intervals resample paired recordings, conditioning on trained checkpoints, not on unseen participants or hardware. Known retention is an experimental control, not a deployable estimator. No latency, energy, hardware or camera-shake conclusion.

This release includes only pooled results and this summary. No individual records, weights, tensors, or manuscript; it is not an end-to-end training release.

## 中文

这是单独的事件相机数据集，不是前面手势断流试验的重复。相机扫视的是静态图片，**没有新增手势受试者**。

- **设计：** 五类物体，训练／验证／测试为 290／95／95 条；读取所选录制前冻结划分。训练用 3 个种子，删除用 3 套配对掩码，都不增加独立样本数。原时间分辨率下干净输入的 SNN 平均平衡准确率 88.07%，超过预设的 60% 门槛。
- **主比较：** 5 个时间箱、保留 25% 事件，按源时间步归一化。指标为 Integral-rate 减固定读出的平衡准确率，单位为百分点。第 0 套掩码下：完整 +9.12、随机删除 −5.61、完整事件等比衰减 −5.96、删除后按已知保留率补偿 +8.77；补偿相对未补偿的配对变化为 +14.39（条件 95% 区间 +7.37 至 +21.75）。三套掩码的点估计方向一致。
- **限制：** 改用实际执行步数归一化后，第 0 套掩码的未补偿差距为 +1.75（区间 −1.05 至 +4.91），说明负差距依赖读出定义。区间固定训练模型，对录制配对重采样；不是跨受试者或硬件的区间。已知保留率是实验对照，不是部署时已解决的估计问题。未测时延、能耗或相机晃动。

本次只发布汇总表和说明，不含逐条录制、模型权重、张量或稿件，也不是可完整重训的发布包。
