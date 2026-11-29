# Evidence brief

Exploratory audit on one fixed N-MNIST split. All values below are observed; complete cells, seed SDs and all comparisons are in the CSV/JSON outputs.

## Native and deletion control

- Retention 1: SNN 97.82 ± 0.05%; ANN 95.98 ± 0.17%; ANN − SNN -1.84 pp (conditional 95% record bootstrap -2.11 to -1.58). ANN with oracle retention compensation 95.98 ± 0.17%; compensated − standard +0.00 pp (95% +0.00 to +0.00).
  Count CNN 97.55 ± 0.12%; CNN − SNN -0.27 pp (conditional 95% bootstrap -0.53 to -0.00); oracle-compensated CNN 97.55 ± 0.12%. All paired CNN contrasts are in the table.
- Retention 0.5: SNN 96.59 ± 0.07%; ANN 94.76 ± 0.07%; ANN − SNN -1.83 pp (conditional 95% record bootstrap -2.18 to -1.46). ANN with oracle retention compensation 94.84 ± 0.08%; compensated − standard +0.08 pp (95% -0.04 to +0.21).
  Count CNN 95.50 ± 0.24%; CNN − SNN -1.09 pp (conditional 95% bootstrap -1.45 to -0.70); oracle-compensated CNN 95.55 ± 0.21%. All paired CNN contrasts are in the table.
- Retention 0.25: SNN 88.74 ± 0.44%; ANN 91.38 ± 0.37%; ANN − SNN +2.64 pp (conditional 95% record bootstrap +2.09 to +3.19). ANN with oracle retention compensation 92.28 ± 0.25%; compensated − standard +0.90 pp (95% +0.62 to +1.20).
  Count CNN 87.92 ± 1.43%; CNN − SNN -0.82 pp (conditional 95% bootstrap -1.41 to -0.19); oracle-compensated CNN 88.58 ± 1.13%. All paired CNN contrasts are in the table.

## Grid-wide results

- Across all 75 non-self same-bin policy comparisons, accuracy differences versus fixed span -60.48 to +61.00 percentage points; 37 are positive, 23 negative, and 15 equal within numerical precision. These are descriptive counts, not independent tests.
- The full paired-contrast CSV retains all directions and confidence intervals, including negative and zero effects.

## Complete-grid guardrails

- Every SNN policy, bin count and retention level is represented for all three seeds. Native predictions are identical across policies; T=40/80 resampling equals native predictions structurally.
- The raw table and summary include both readout sensitivity variants for every SNN cell. The bias-free variant changes argmax only; it is not a calibrated probability model. Inspect sensitivity before attributing effects to dynamics.
- ANN and count-CNN oracle compensation use the known synthetic retention probability: (logits − output bias)/p + output bias. Positive homogeneity of their bias-free hidden layers makes it exactly equivalent to dividing retained counts by p. This does not recover deleted information and requires knowledge of p.
- Paired intervals resample the same 10,000 original test records after averaging seed-level correctness differences. Intervals are conditional on three trained models per architecture and one dataset; cross-architecture comparisons involve six checkpoints. No multiple-comparison adjustment or causal claim is made.
- Balanced accuracy, the unweighted mean of class recalls, was added before test outcomes as a secondary descriptive measure; accuracy remains primary. Full per-cell balanced accuracy and seed SD are in the tables.
- Overflow is the fraction of neuron-steps with pre-reset voltage ≥2, and overshoot is mean positive excess above threshold. They are proxies, not direct counts of missed spikes. Elapsed time includes preprocessing and transfer, so it is not isolated model latency or energy.
- A single corruption draw per severity limits generalization; event deletion changes information and rate together. Fine resampling equality follows from nested bins, and is not independent validation.
- Training: 54,001 records; validation: 5,999; test: 10,000.
- N-MNIST displays static digits. The fixed 320 ms test window excluded 88 of 42,036,067 events; the full original training split excluded none.
