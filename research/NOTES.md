# Research notes: C-MAPSS RUL prediction

_Last reviewed: 2026-11-29_

## Research question

Can a compact LSTM use recent C-MAPSS operating-setting and sensor sequences to estimate the number of simulated cycles remaining before failure?

## Evidence and scope

- NASA describes C-MAPSS as a high-fidelity simulation of nominal and fault-related turbofan degradation, with measurements taken across flight cycles. The benchmark is simulated data; it should not be described as real aircraft telemetry.
- The standard benchmark consists of four subsets with different combinations of operating conditions and fault modes. FD001 is a deliberately narrow first experiment; it does not establish robustness across the other subsets.
- The project uses 21 sensor channels plus 3 operating settings. The engine ID and cycle identify/group sequence rows; they are excluded from the feature tensor.
- This repository reports a preliminary repeated validation study with its splits and environment captured in a result artifact; it does not claim operational performance or blind test generalization.

## Design decisions to revisit

1. **Target cap (125 cycles):** commonly used in benchmark workflows to reduce early-life ambiguity. Compare against uncapped targets with validation engines only.
2. **Window length (30):** a simple recent-history horizon. Sweep plausible lengths (for example 15, 30, 50) without consulting official test labels.
3. **Operating settings:** included alongside sensors because FD002/FD004 vary operating conditions. For controlled comparisons, ablate settings and assess normalization/condition clustering.
4. **Validation split:** engines, not rows, are assigned to partitions to prevent sequence overlap leakage.
5. **Metrics:** report MAE, RMSE, and asymmetric score. Include per-engine predictions and uncertainty in future work.

## Suggested experiment plan

- Extend the grouped FD001 study with alternative censoring distributions, window lengths, and target caps; preregister each comparison before execution.
- Repeat the grouped protocol on FD002–FD004 and report each subset separately.
- Change one factor at a time: sensor-only vs sensors+settings; target cap; sequence length; LSTM size.
- Before making a final test claim, obtain an untouched cohort or define a frozen protocol for a fresh independent evaluation; the official FD001 test labels have already been inspected during integration.
- Repeat on FD002–FD004 and report each subset separately; avoid pooling results without explaining differing conditions and faults.

## Experiment log template

| Date | Commit | Subset | Seed | Config | Validation MAE/RMSE | Official test MAE/RMSE/score | Notes |
|---|---|---|---:|---|---|---|---|
| 2026-11-29 | See primary result artifact | FD001 | 42 + fold index | 5-fold grouped CV; hidden 32; max 20 epochs | OOF LSTM 10.309 / 13.808 | Not reported as blind | Paired bootstrap vs ridge: MAE delta −8.144, 95% interval [−10.497, −5.745]; synthetic censoring |
| 2026-11-29 | See exploratory result artifact | FD001 | 42, 43, 44 | 30-cycle window; cap 125; 5 epochs | LSTM 12.498 ± 2.270 / 16.034 ± 1.854 | Not reported as blind | Three engine-level validation splits; exploratory |

## Open questions

- How much do operating settings improve performance under multi-condition subsets?
- Does a recurrent model outperform a simpler model under identical engine-level splits and preprocessing?
- How stable are errors across engine trajectories, and do prediction intervals achieve useful coverage?
- How sensitive is the result to the cap and the sequence horizon?

See [SOURCES.md](../SOURCES.md) for traceable sources.


## Implementation smoke check (not a benchmark)

On 2026-11-29, the real FD001 archive was downloaded and used to exercise the full CLI path on CPU: one training epoch, a capped sample of 256 training windows, checkpoint save/load, official test evaluation, and prediction from a test-engine CSV. The path completed successfully. The quick run reported validation MAE 83.428 cycles, official-test MAE 74.830, RMSE 85.592, asymmetric score 529851.040, and a 0.67-cycle prediction for the sample CSV. The model uses a Softplus output to keep predicted RUL positive. These values come from a deliberately undertrained one-epoch smoke test and must not be presented as expected or competitive model performance.

Environment: Python 3.13.12, PyTorch 2.8.0+cpu, NumPy 2.3.5, pandas 2.3.3. The ten regression tests passed. A stronger study should add more seeds, longer training, and an untouched external cohort.

## Repeated validation study (exploratory)

On 2026-11-29, a repeated FD001 comparison was completed using the archive identified in the README and `research/results/FD001_validation_3seed_5epoch.json`. The three seeds (42, 43, 44) each held out 20 whole training engines; statistics below summarize those three distinct splits. All models use the same train-only normalization, 30-cycle windows, and 125-cycle target cap. Each LSTM trained for up to five epochs on all windows from its training engines, and the checkpoint with the lowest validation MAE was retained. The ridge baseline uses endpoint, window-mean, and first-to-last-change summaries with alpha 100; the constant baseline predicts the training-row median.

| Method | Validation MAE (cycles), mean ± sample SD | Validation RMSE (cycles), mean ± sample SD |
|---|---:|---:|
| LSTM | 12.498 ± 2.270 | 16.034 ± 1.854 |
| Ridge endpoint summary | 15.199 ± 0.605 | 18.965 ± 0.649 |
| Training-label median | 35.935 ± 0.857 | 44.774 ± 1.592 |

This is preliminary validation evidence only: five epochs is a short training budget, there are three overlapping engine holdouts, and the standard deviations are not confidence intervals. Do not claim statistical significance or generalization to FD002–FD004 or physical engines from these numbers.

### Test-set exposure disclosure

The official FD001 test files and RUL labels were accessed during earlier development to confirm the downloader, checkpoint loading, evaluator, and inference path end to end. That was useful integration testing, but it means the official cohort is no longer blind for this project. The repeated validation study above did not read test labels. Future test metrics should be treated as exploratory unless an independent untouched cohort is obtained or a protocol is frozen before a fresh evaluation.

### Data fingerprint

The downloaded FD001 training, test, and RUL file SHA-256 values are recorded in the README and the JSON result artifact. Raw files and trained checkpoints remain excluded from Git.

## Primary validation: grouped five-fold out-of-fold study

The project’s primary empirical result is `research/results/FD001_5fold_grouped_cv.json`. It uses all 100 FD001 training engines in five disjoint 80/20 grouped folds. A single random endpoint is created for each validation engine by sampling a censor fraction uniformly between 0.50 and 0.95 of that trajectory’s failure cycle. The model sees only cycles through that cutoff; remaining cycles form the actual endpoint RUL. Each engine contributes one OOF prediction. No FD001 benchmark test files or labels are read by the study script.

The model is a two-layer 32-hidden-unit LSTM, trained on full windows from each fold’s 80 training engines. Inputs are 30-cycle windows with 24 train-normalized settings/sensor features; row-level targets are capped at 125. Up to 20 epochs are run with patience 5; checkpoint selection minimizes validation endpoint MAE after capping predictions and targets. The ridge baseline uses the same training fold and endpoint window summaries; the median baseline uses the training fold’s capped row-label median.

| Method | OOF MAE | OOF RMSE | Asymmetric score sum |
|---|---:|---:|---:|
| LSTM | 10.309 | 13.808 | 349.200 |
| Ridge endpoint summary | 18.454 | 22.059 | 1,404.813 |
| Training-label median | 44.830 | 51.501 | 102,126.812 |

For paired LSTM-minus-ridge engine MAE, the observed difference is −8.144 cycles and the percentile 95% paired bootstrap interval is [−10.497, −5.745], using 5,000 resamples of held-out engines. This interval is conditional on the five fitted fold models; it does not incorporate retraining, hyperparameter search, or dataset uncertainty. It is not a clinical/operational reliability guarantee or proof of broad generalization.

**Scope limitations:** the censoring scheme is a documented synthetic design and may not match the official test censoring mechanism. The study covers FD001 only. The official test labels were accessed earlier to debug software integration, so that benchmark cohort is not blind for this repository; no official-test result is used as confirmatory evidence. The one-epoch smoke metrics and three-seed row-level comparison below are exploratory only.

The full per-engine OOF predictions are in `research/results/FD001_oof_predictions.csv`. Run `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python research/run_grouped_cv.py --help` for options; the exact configuration is saved in the result JSON and shown in the README.
