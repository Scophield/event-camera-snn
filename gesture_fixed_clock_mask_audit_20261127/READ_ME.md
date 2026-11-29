# DVS Gesture: fixed-clock loss qualification

## Source audit
Existing BG reader gesture_prepare.py (SHA BD141A3A72AB613CF006434B4B078E767D9596C7B05C4EF6142C28452E993CF3), lines 96–123, derives bin edges from the supplied segment endpoints, not the first/last surviving event. Existing TRAIN clock smoke train_clock_smoke.py (SHA 6E834AF0ABA115C39B573C36BDE0AAFBF453AA1145B82F287F96CF4B6C6B06A5), lines 56–86, uses the first event of the original replay as anchor and a 50ms integer clock, with a causal observed-arrival frontier. It has no masking arm. Preserve the original anchor in any post-acquisition masking experiment. Do not present this as a bug in the current loader or as proof of live sensor timing.

NeuroBench public checkpoint example: https://github.com/NeuroBench/neurobench/blob/61357d92b6fc7cbe01f29ce180ef426f5415ba79/examples/dvs_gesture/benchmark_snn.py
Tonic v1.4.0 slicing: https://github.com/neuromorphs/tonic/blob/v1.4.0/tonic/slicers.py
EventDrop prior art already uses random, spatial and temporal dropping: https://www.ijcai.org/proceedings/2021/97
Potential contribution is not the mask. It is a causal fixed-observation-clock comparison of gap structure at equal retained counts, plus consumer-receipt evidence.

## Staged experiment
1. Separate unmodified public-reference inference (stock checkpoint, labels used solely to evaluate, no tuning) from our fixed-clock method. Example accuracy is not a ranked score or independently reproduced here.
2. TRAIN-only existing 12 matched paced windows first, no changes to held-out data. Offline loss ablation: use frozen source start/end and candidate cutoffs before dropping; random without replacement matches the exact retained count of a seeded contiguous gap after any declared denoising. If claiming transport loss, only a verifiable source watermark or protocol-defined frontier can support scheduling/coverage; no unique timestamp or eligible interval may be synthesized during silence. Keep empty bins, missing receipts, no decision, and ambiguous records.
3. Real comparative gate: freeze metric, loss severities, seeds, model checkpoint-selection rule, consumer and deadline on training-only subjects. When separately qualified, use paired held-out subjects with subject-level intervals, jointly report classification and consumer receipt, and stop if improvement disappears when preserving the clock or comes only from dataset-test tuning. The 12 overlapping windows do not supply 12 independent trials.

QA: run python -B mask_clock_selftest.py. All 512 synthetic paired tests and 3 boundary tests passed. The 90ms timestamp stays in fixed bin 90, but endpoint-normalization moves it to 75 or 112. No model, raw data, timed hardware or official rank measured.
