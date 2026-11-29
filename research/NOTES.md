# Research notes: C-MAPSS RUL prediction

_Last reviewed: 2026-11-29_

## Research question

Can a compact LSTM use recent C-MAPSS operating-setting and sensor sequences to estimate the number of simulated cycles remaining before failure?

## Evidence and scope

- NASA describes C-MAPSS as a high-fidelity simulation of nominal and fault-related turbofan degradation, with measurements taken across flight cycles. The benchmark is simulated data; it should not be described as real aircraft telemetry.
- The standard benchmark consists of four subsets with different combinations of operating conditions and fault modes. FD001 is a deliberately narrow first experiment; it does not establish robustness across the other subsets.
- The project uses 21 sensor channels plus 3 operating settings. The engine ID and cycle identify/group sequence rows; they are excluded from the feature tensor.
- This repository establishes a runnable baseline and does not claim a score until an experiment has actually run and its environment and split are recorded. No performance result is fabricated here.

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
- After model selection, evaluate once on official FD001 test labels and report all metrics plus the exact command/checkpoint.
- Repeat on FD002–FD004 and report each subset separately; avoid pooling results without explaining differing conditions and faults.

## Experiment log template

| Date | Commit | Subset | Seed | Config | Validation MAE/RMSE | Official test MAE/RMSE/score | Notes |
|---|---|---|---:|---|---|---|---|
| — | — | — | — | No run recorded yet | — | — | Baseline implementation only |

## Open questions

- How much do operating settings improve performance under multi-condition subsets?
- Does a recurrent model outperform a simpler model under identical engine-level splits and preprocessing?
- How stable are errors across engine trajectories, and do prediction intervals achieve useful coverage?
- How sensitive is the result to the cap and the sequence horizon?

See [SOURCES.md](../SOURCES.md) for traceable sources.


## Implementation smoke check (not a benchmark)

On 2026-11-29, the real FD001 archive was downloaded and used to exercise the full CLI path on CPU: one training epoch, a capped sample of 256 training windows, checkpoint save/load, official test evaluation, and prediction from a test-engine CSV. The path completed successfully. The quick run reported validation MAE 83.428 cycles, official-test MAE 74.830, RMSE 85.592, asymmetric score 529851.040, and a 0.67-cycle prediction for the sample CSV. The model uses a Softplus output to keep predicted RUL positive. These values come from a deliberately undertrained one-epoch smoke test and must not be presented as expected or competitive model performance.

Environment: Python 3.13.12, PyTorch 2.8.0+cpu, NumPy 2.3.5, pandas 2.3.3. The seven regression tests passed. A proper result requires repeated seeds, a fully trained model, documented validation selection, and a separately reported official test evaluation.
