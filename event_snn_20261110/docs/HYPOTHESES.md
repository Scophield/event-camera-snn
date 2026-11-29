# Hypothesis bank (before final test outcomes)

|ID|Prediction|Competing explanation / counterargument|Discriminating experiment|Status|
|---|---|---|---|---|
|H1|Changing event bin width exposes reset saturation beyond a mere time-constant mismatch.|Established integral/state-space mapping may already explain apparent effects; semantics of count versus rate encoding may dominate.|Shared weights; no adaptation, exp-leak, integral mapping; record excess residual charge and multi-emission incidence.|Candidate; not a novelty claim|
|H2|Independent event loss and bin-phase shifts expose failures not visible in native clean accuracy.|Effects may be ordinary loss of spatial evidence, also present in a total-count ANN.|Paired inputs across models; static total-count ANN; deterministic thinning; all severity results reported.|Candidate|
|H0|A static total-count ANN matches or exceeds compact SNN on N-MNIST.|Static digit semantics are sufficient; results cannot establish dynamic scene recognition.|Same official data split and hidden width; ANN and SNN evaluated honestly, without claiming identical compute.|Required control|

N-MNIST uses real ATIS recordings of displayed static digits. This is an event-camera mechanism pilot, not evidence of temporal reasoning or deployment energy savings. Original recordings are analysis units; seed repetitions quantify optimization variability, not independent datasets.

## Decisions made before held-out evaluation
- H1 was retained as a numerical audit, not a new mechanism claim. Literature review found direct prior discussion of integral mappings and the one-spike-per-bin limitation.
- H2 was narrowed to event deletion crossed with nested resolution changes. Bin-phase shifts were deferred before the test stage: unequal boundary-bin durations require another carefully defined control, and recent prior work already covers that direction. No phase result is claimed.
- H0 remains a required alternative. A spatially structured count CNN was added before the first held-out test result to avoid treating a fully connected ANN as the strongest digital comparison. All native and deletion results will be retained.
- An original DVS128 Gesture extension was accepted after public-data access succeeded. Its full, offline annotated segments test another data distribution; they do not establish causal streaming behavior. Subject separation, cluster uncertainty and balanced accuracy are required.
- No new architecture or publication-level novelty is established by this pilot. The deliverable is a reproducible empirical starting point with explicit follow-up requirements for the student.
