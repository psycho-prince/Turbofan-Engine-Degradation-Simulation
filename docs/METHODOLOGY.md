# Modeling methodology

## Task definition

Estimate remaining useful life (RUL), in simulated operating cycles, from a recent multivariate sensor window for one engine. This is a regression task, not a direct binary failure alarm.

## Processing

1. Parse the whitespace-delimited files with 26 columns and order rows by engine ID and cycle.
2. Derive training RUL from each complete run-to-failure trajectory.
3. Split whole engine IDs into training and validation groups with a seeded shuffle (default validation fraction 0.20).
4. Fit per-feature mean and standard deviation on training-engine rows only; reuse these values for validation, test, and inference.
5. Create right-aligned sequences of 30 cycles. Short histories are left-padded by repeating the first available observation.
6. Cap training/validation targets at 125 cycles.

The official test set is retained as an evaluation cohort, separate from the train/validation selection process. Do not tune hyperparameters repeatedly against its score and then present it as an untouched final result.

## Network and optimization

The default network is a two-layer, 64-unit LSTM followed by a 32-unit ReLU layer and Softplus output so predicted RUL remains positive. It is trained with AdamW, mean squared error, gradient norm clipping at 1.0, and validation MAE checkpoint selection. Seeds are set for Python, NumPy, and PyTorch; GPU kernels can still introduce nondeterminism depending on device and backend.

## Metrics

- **MAE** and **RMSE** are measured in cycles.
- **NASA asymmetric score** penalizes late predictions (predicted RUL below actual) and early predictions differently: `exp(-d/13)-1` for negative error and `exp(d/10)-1` otherwise, summed across engines. Lower is better.

The code reports `prediction - actual` as error. State the metric definition and whether it is a per-engine mean or dataset sum when comparing results from different tools.

## Reproducibility record

A checkpoint stores the feature normalization parameters, architecture size, sequence length, RUL cap, subset, seed, and validation metrics. Record the Python/PyTorch versions, device, exact command, and source archive checksum alongside any published result.

## Known limitations

- FD001 is the default entry point; FD002–FD004 are accepted by the parser but need separate evaluation before claiming comparable performance.
- A random engine-level holdout measures within-subset generalization, not transfer to a new operating regime or physical engine fleet.
- Simulated sensors and failure processes differ from real aircraft data; benchmark performance is not evidence of operational readiness.
- A point estimate has no calibrated uncertainty interval and does not account for maintenance policy, costs, or censoring outside the benchmark setup.
- Sequence padding and target capping are modeling choices, not properties guaranteed by NASA.

## Reference baselines

`cmapss-rul baseline` reports two held-out-engine comparators on the same split:

- **Training-label median:** median of capped training-row RUL, repeated as the validation prediction.
- **Ridge endpoint summary:** closed-form ridge regression (`alpha=100`) over the latest normalized feature values, window means, and first-to-last changes. Its engineered features are standardized using the training windows only.

`research/run_validation_study.py` repeats this comparison with different seeded engine-level holdouts and trains the LSTM on the full training windows for each run. The script selects the checkpoint by validation MAE and writes the per-seed engine IDs and results to JSON. The aggregate mean and sample standard deviation describe run variability; they are not confidence intervals. The official test cohort is not part of the repeated study.

## Grouped endpoint cross-validation

The primary study uses five disjoint folds over the 100 FD001 training engines. A validation endpoint for each engine is censored at a seeded random fraction from 0.50 to 0.95 of its failure cycle; the model receives only the prefix and is scored against the remaining cycles. All feature scaling is fit on the fold's training engines. One endpoint prediction per engine is pooled for out-of-fold MAE, RMSE, and asymmetric score. A paired bootstrap resamples engines 5,000 times to estimate the interval for the LSTM-minus-ridge MAE difference.

The endpoint censor distribution is an explicit synthetic validation choice, not an assertion about the official test censoring process. The bootstrap interval is conditional on these fold models and does not include refitting or model-selection uncertainty. See the result JSON for fold assignments, cutoffs, predictions, and environment.
