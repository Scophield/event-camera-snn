# Frozen core protocol v1

Frozen before held-out test accuracy is read, 2026-11-11 JST. Training hyperparameters are chosen from hardware feasibility, not target test outcomes. This is an exploratory numerical audit with predeclared reporting, not a registered confirmatory trial.

## Scientific scope
Question: how do temporal-resolution mappings behave when summed event counts, reset coefficients and finite spike capacity are made explicit? A second axis removes events independently. Neither parameter mapping nor its known finite-spike limitation is claimed novel.

## Data and preprocessing
Official N-MNIST v1 archives, DOI10.17632/468j46mzdv.1, with published MD5 verification. Stratified 10% validation from official training archive using seed20261110; all remaining training records; complete official test archive held out. Source filenames retained in data/processed/split_manifest.json. Downsample spatial coordinates34x34 to17x17 by integer division2, preserving ON/OFF separately (578 features). Decode overflow markers; fix observation interval[0,320000)microseconds. Report every excluded event and timestamp extrema. Integer event histograms preserve all retained counts. Train20 bins; val/test80finebins aggregated into5,10,20,40,80 nested bins. No clipping, normalization by sample event count, random cropping, or time reversal.

## Models and optimization
Compact LIF SNN:578-to128 bias-free input linear, threshold1, source beta0.8, pre-reset voltage with delayed reset coefficient0.8; source20updates;128-to10 affine readout of summed spikes/20. Input counts scaled0.25. Surrogate derivative1/(1+10|u-theta|)^2; gradients propagate through reset. Adam lr0.003, weight_decay1e-4, norm clip1; cosine schedule to0.0003 over40epochs; batch128. Seeds11,22,33. Select checkpoint by highest clean source-resolution validation accuracy, ties keep first. Identical-width static event-count ReLU ANN: summed counts scaled0.25/20, same input/output matrix shapes, optimizer, epochs, seeds. This equal parameter-count control does not imply equal training compute.

## Shared-weight inference policies
Let rho=20/T, beta'=beta^rho and g=(1-beta')/(1-beta).
- fixed: source parameters unchanged.
- leak_only: beta', original reset0.8, original input scale.
- physical: beta', resetbeta', original input scale; preserves immediate soft-reset convention.
- integral_rate: beta', reset0.8*g, input scale multipliedg/rho. Prior-inspired scalar specialization with source-bin-equivalent forcing.
- integral_literal: beta', reset0.8*g, input scale multipliedg. Deliberately exposes direct application of a current/state mapping to summed-count amplitudes; not an exact reproduction of the prior architecture with normalization.
- resample: aggregate finer inputs or uniformly distribute coarse counts onto20sourcebins, then source network. Report20updates even when inputTis5/10/40/80.
All nativeT20policies must have identical logits. FineT40/80 resampling must recoverT20logits exactly (floating tolerance2e-5).

## Stress matrix and analysis
T=5,10,20,40,80; retentionp=1,0.5,0.25. Generate binomial independent event retention within every80-bin/polarity/pixel cell with per-record seed937+rowindex; reuse exactly the same thinned fine-grid histogram for every policy and resolution. This is distributionally equivalent to eventwise independent Bernoulli deletion for these nested bins. Thinning changes information and event rate; it is not pure temporal resampling. No bin-phase stress in corev1.

Report all cells, seeds, native and stressed accuracy, NLL, prediction flips, hidden spikes, excess-voltage fraction and overshoot. Error bars across three optimization seeds are SD, not population confidence. Paired bootstrap over10,000 original test recordings may estimate uncertainty of method differences averaged over the three fixed trained models; explicitly conditional on those models, no pseudo-replication of seeds as records. No hypothesis-significance fishing or cell selection. Treat within-grid overflow associations as descriptive, not proof of causation. Record-level prediction files and full CSV/JSON supplied.

## Limits and stopping
N-MNIST comes from static digits viewed by moving ATIS, so accuracy cannot show dynamic semantic understanding. No silicon power/energy measurement; spike counts are activity diagnostics. One dataset and one small architecture support pilot conclusions only. GPU throughput probe is a synthetic minibatch feasibility measure. Instrumented full evaluation includes preprocessing/copying and is not bare model latency. Stop an experiment if available memory threatens other tasks; save last/best checkpoints. Do not tune policies after inspecting test outcomes. Finish the most complete truthful report before12:00JST.
