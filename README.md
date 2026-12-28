# Event-camera SNN experiments

[简体中文](README.zh-CN.md)

- `event_snn_20261110/`: N-MNIST and DVS128 Gesture experimental code, protocols, aggregate tables, and figures.
- `gesture_train_matched_loss_20261127/`: fixed-clock equal-count loss comparison (one training recording; 12 overlapping windows), input counts, model diagnostics, and figures.
- `gesture_fixed_clock_mask_audit_20261127/`: synthetic invariance checks only.

## Run or reproduce

See the [running guide](RUNNING.md) for a dataset-free quick check, saved results and baseline training commands.

## New: labeled validation

The [labeled fixed-clock replay](gesture_train_matched_loss_20261127/LABELED_VALIDATION.md) compares clean, contiguous loss and equal-count scattered loss on 155 known-onset gesture clips from three validation participants. It does not replace the earlier unlabeled pilot or use the final test split.

[Gap timing and duration sensitivity](gesture_train_matched_loss_20261127/PHASE_DURATION_VALIDATION.md) reports six matched-count comparisons on that same validation set; it is not a new cohort.

The [equal-count early-versus-late control](gesture_train_matched_loss_20261127/PHASE_LOCAL_EQUAL_COUNT.md) holds the number of removed events fixed across two candidate windows in each clip.

[Crossed replay with matched event counts](gesture_train_matched_loss_20261127/PHASE_CROSSED_REPLAY.md) compares which 250 ms event block is kept and where it is placed, using the same validation clips and frozen models.

[External N-Caltech101: retention and readout](event_snn_20261110/external_ncaltech101/README.md) reports a separate held-out static-image event-camera check, with pooled results only.

[Native timestamp-paced CPU replay](event_snn_20261110/paced_replay/README.md) measures software timing through independent result receipt on one training recording, separately from the loss benchmarks.

[Controlled ingress pause](event_snn_20261110/paced_replay/CONTROLLED_STALL.md) compares two timings of the same pause and shows which output misses the screening budget.

[Incremental archive decode](event_snn_20261110/paced_replay/IN_STREAM_DECODE.md) checks input integrity and result delivery when AEDAT decoding runs during replay.

**[Short-prefix receiver-budget diagnostics (2026-12-28)](event_snn_20261110/receiver_budget_20261228/README.md)**: retrospective grouped classification, stronger spatial baseline, paired pacing comparison, budget sweep and dataset-free aggregate checks.

## Interpretation
The offline baseline and pilot are not a real-time hardware benchmark. Identical retained counts produced different temporal structure, but neither frozen model changed its predicted class in the original unlabeled pilot. The paced replay adds a software timing pilot, not live sensor-to-decision latency, an application deadline test, or a camera-shake experiment.

## Reuse and what is not included
This is a curated snapshot, not a standalone reproduction of every run. The raw recording, pretrained weights, training ledgers, derived input tensors, local environment details, and unpublished manuscript are not included. Use the original dataset providers and license conditions; provision the pinned dependencies described by the original scripts separately. Do not copy new outputs verbatim from research drives. Add only reviewed scripts, aggregate results, figures, and non-sensitive configurations; identify the experimental unit, split, assumptions, and reproduction limitations in each progress snapshot.
