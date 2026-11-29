# Evidence brief

Exploratory audit on one fixed DVS128Gesture split. All values below are observed; complete cells, seed SDs and all comparisons are in the CSV/JSON outputs.

## Native and deletion control

- Retention 1: SNN 69.33 ± 1.64%; ANN 69.68 ± 0.72%; ANN − SNN +0.35 pp (conditional 95% subject bootstrap -2.94 to +3.38). ANN with oracle retention compensation 69.68 ± 0.72%; compensated − standard +0.00 pp (95% +0.00 to +0.00).
  Count CNN 74.77 ± 1.31%; CNN − SNN +5.44 pp (conditional 95% bootstrap +1.34 to +8.66); oracle-compensated CNN 74.77 ± 1.31%. All paired CNN contrasts are in the table.
- Retention 0.5: SNN 61.81 ± 2.76%; ANN 69.68 ± 1.60%; ANN − SNN +7.87 pp (conditional 95% subject bootstrap +1.18 to +14.24). ANN with oracle retention compensation 69.68 ± 1.00%; compensated − standard -0.00 pp (95% -1.09 to +0.83).
  Count CNN 74.31 ± 0.92%; CNN − SNN +12.50 pp (conditional 95% bootstrap +5.30 to +20.17); oracle-compensated CNN 74.31 ± 1.74%. All paired CNN contrasts are in the table.
- Retention 0.25: SNN 50.46 ± 1.71%; ANN 68.98 ± 1.31%; ANN − SNN +18.52 pp (conditional 95% subject bootstrap +13.51 to +23.74). ANN with oracle retention compensation 69.68 ± 1.31%; compensated − standard +0.69 pp (95% -1.01 to +2.27).
  Count CNN 73.96 ± 1.59%; CNN − SNN +23.50 pp (conditional 95% bootstrap +17.41 to +29.71); oracle-compensated CNN 74.77 ± 1.22%. All paired CNN contrasts are in the table.

## Grid-wide results

- Across all 75 non-self same-bin policy comparisons, accuracy differences versus fixed span -17.48 to +21.76 percentage points; 35 are positive, 22 negative, and 18 equal within numerical precision. These are descriptive counts, not independent tests.
- The full paired-contrast CSV retains all directions and confidence intervals, including negative and zero effects.

## Complete-grid guardrails

- Every SNN policy, bin count and retention level is represented for all three seeds. Native predictions are identical across policies; T=40/80 resampling equals native predictions structurally.
- The raw table and summary include both readout sensitivity variants for every SNN cell. The bias-free variant changes argmax only; it is not a calibrated probability model. Inspect sensitivity before attributing effects to dynamics.
- ANN and count-CNN oracle compensation use the known synthetic retention probability: (logits − output bias)/p + output bias. Positive homogeneity of their bias-free hidden layers makes it exactly equivalent to dividing retained counts by p. This does not recover deleted information and requires knowledge of p.
- Paired intervals resample 6 held-out subjects as clusters, retaining all records within each sampled subject; the pooled-record estimand weights subjects by their record counts. Six or similarly few subjects limit interval reliability. Intervals are conditional on three trained models per architecture and one dataset; cross-architecture comparisons involve six checkpoints. No multiple-comparison adjustment or causal claim is made.
- Balanced accuracy, the unweighted mean of class recalls, was added before test outcomes as a secondary descriptive measure; accuracy remains primary. Full per-cell balanced accuracy and seed SD are in the tables.
- Overflow is the fraction of neuron-steps with pre-reset voltage ≥2, and overshoot is mean positive excess above threshold. They are proxies, not direct counts of missed spikes. Elapsed time includes preprocessing and transfer, so it is not isolated model latency or energy.
- A single corruption draw per severity limits generalization; event deletion changes information and rate together. Fine resampling equality follows from nested bins, and is not independent validation.
- Training: 1,020 records; validation: 156; test: 288.
