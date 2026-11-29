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

- Establish a reproducible FD001 baseline with seeds 42, 43, and 44; retain engine-level validation metrics for every run.
- Compare against simple baselines (constant training median RUL and a non-sequential regression model).
- Change one factor at a time: sensor-only vs sensors+settings; target cap; sequence length; LSTM size.
- Before making a final test claim, obtain an untouched cohort or define a frozen protocol for a fresh independent evaluation; the official FD001 test labels have already been inspected during integration.
- Repeat on FD002–FD004 and report each subset separately; avoid pooling results without explaining differing conditions and faults.

## Experiment log template

| Date | Commit | Subset | Seed | Config | Validation MAE/RMSE | Official test MAE/RMSE/score | Notes |
|---|---|---|---:|---|---|---|---|
| 2026-11-29 | See result artifact | FD001 | 42, 43, 44 | 30-cycle window; cap 125; 5 epochs | LSTM 12.498 ± 2.270 / 16.034 ± 1.854 | Not reported as blind | Three engine-level validation splits; exploratory |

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
