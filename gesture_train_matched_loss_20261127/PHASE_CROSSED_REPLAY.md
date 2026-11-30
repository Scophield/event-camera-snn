# Does the gap matter because of when it falls, or what it removes?

Exploratory replay on the same validation set: 155 gesture prefixes, 13 recordings, 3 participants held out from training. Both models and the 2 s readout were frozen. We removed two 250 ms windows beginning at 750 ms and 1500 ms, then restored either original event block in either window. Moving a given block preserves its count, its within-block sequence and the time-summed per-pixel/per-polarity counts. All other time bins stayed the same. The two native placements exactly reproduce the two full-blackout inputs. Their correct counts matched the prior run (early gap / late gap: SNN 98/105, ReLU 99/106, each out of 155).

A second control used 32 samples per donor per clip, taking the same number of events from the two source blocks (the smaller original count in each clip). For each donor, both positions and both models received the identical sample. The event counts are thus equal across all four conditions within each draw.

| Participant-equal correctness contrast (percentage points) | SNN: full | ReLU: full | SNN: count-matched | ReLU: count-matched |
|---|---:|---:|---:|---:|
| Early-source minus late-source events, averaged over the two positions | +4.97 | +4.97 | +4.64 | +4.40 |
| Move the early-source block from 750 ms to 1500 ms | −0.69 | 0.00 | +0.15 | 0.00 |
| Move the late-source block from 750 ms to 1500 ms | +1.95 | +1.52 | +2.52 | +1.28 |

The count-matched early-source accuracy advantage was positive for all three participants in each model and stable across the two halves of the 32 draws. The placement effect differed by source: for both models, moving the early-source block later reduced the true-class logit margin for all three participants, whereas moving the late-source block later increased it for all three. Accuracy and margin need not move together.

**Interpretation.** In this replay the source difference persisted after count matching and was larger than either accuracy change from moving the same block. Timing still matters: moving a block also changes its alignment to the rest of the gesture and the time remaining before readout. Equal-count subsampling can alter event density and structure. These tests on the same three people are not an independent replication, a live sensor experiment, or evidence of one architecture's superiority. The final test was not accessed.

## 中文

在同一批验证数据（155 段、13 次录制、3 位未参与训练的受试者）上，把从 750 ms 和 1500 ms 开始的两个 250 ms 窗口同时置空，再把任一原始事件块放回任一位置，保持其余输入和 2 秒判决时限不变。原位放回精确复现了两档完整断流输入。第二轮把两块按每段较小的事件数精确抽样，32 次，且同一份样本用于两个位置和两个模型。

**事件数相同后，用早段事件仍比用晚段事件多答对约 4.64 / 4.40 个百分点（SNN / ReLU，先按人算再平均）。** 但位置不是无关的：同一份晚段事件放回较晚的位置，准确率提高 2.52 / 1.28 个百分点；移动早段事件的准确率变化较小，但两模型的正确类别分数余量均下降。这个探索结果更支持「截掉了什么」比单看「第几毫秒断流」更有解释力；不能把这种合成重放解释成真实运动中纯粹的时钟因果效应。未训练新模型、未动最终测试集。
