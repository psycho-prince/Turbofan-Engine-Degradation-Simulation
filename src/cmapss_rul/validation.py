"""Engine-grouped cross-validation helpers and paired bootstrap summaries."""

from __future__ import annotations

import numpy as np


def grouped_engine_folds(units: np.ndarray, folds: int = 5, seed: int = 42) -> list[np.ndarray]:
    """Partition engine IDs into deterministic, non-overlapping folds."""
    unique = np.array(sorted(set(int(unit) for unit in units)), dtype=np.int64)
    if folds < 2 or folds > len(unique):
        raise ValueError("folds must be between 2 and the number of unique engines")
    shuffled = unique.copy()
    np.random.default_rng(seed).shuffle(shuffled)
    return [part.astype(np.int64) for part in np.array_split(shuffled, folds)]


def paired_bootstrap_mae(
    actual: np.ndarray,
    prediction_a: np.ndarray,
    prediction_b: np.ndarray,
    samples: int = 10_000,
    seed: int = 42,
) -> dict[str, list[float] | float]:
    """Bootstrap engine-level MAE and paired MAE difference (A minus B)."""
    actual = np.asarray(actual, dtype=np.float64)
    prediction_a = np.asarray(prediction_a, dtype=np.float64)
    prediction_b = np.asarray(prediction_b, dtype=np.float64)
    if not (len(actual) == len(prediction_a) == len(prediction_b)) or len(actual) == 0:
        raise ValueError("actual and predictions must be non-empty arrays of equal length")
    if samples < 100:
        raise ValueError("at least 100 bootstrap samples are required")
    error_a = np.abs(prediction_a - actual)
    error_b = np.abs(prediction_b - actual)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(actual), size=(samples, len(actual)))
    means_a = error_a[draws].mean(axis=1)
    means_b = error_b[draws].mean(axis=1)
    difference = means_a - means_b
    point_difference = float(error_a.mean() - error_b.mean())
    return {
        "mae_a_95_ci": [float(x) for x in np.quantile(means_a, [0.025, 0.975])],
        "mae_b_95_ci": [float(x) for x in np.quantile(means_b, [0.025, 0.975])],
        "mae_difference_a_minus_b": point_difference,
        "mae_difference_95_ci": [float(x) for x in np.quantile(difference, [0.025, 0.975])],
        "bootstrap_samples": samples,
    }
