"""Tests for grouped CV and paired uncertainty summaries."""

import numpy as np
import pytest

from cmapss_rul.validation import grouped_engine_folds, paired_bootstrap_mae


def test_grouped_folds_are_disjoint_complete_and_deterministic():
    units = np.arange(1, 101)
    folds = grouped_engine_folds(units, folds=5, seed=17)
    assert [len(fold) for fold in folds] == [20] * 5
    assert sorted(np.concatenate(folds).tolist()) == units.tolist()
    assert all(set(folds[i]).isdisjoint(set(folds[j])) for i in range(5) for j in range(i))
    again = grouped_engine_folds(units, folds=5, seed=17)
    assert all(np.array_equal(a, b) for a, b in zip(folds, again))


def test_grouped_folds_reject_invalid_fold_count():
    with pytest.raises(ValueError, match="between"):
        grouped_engine_folds(np.array([1, 2]), folds=3)


def test_paired_bootstrap_reports_engine_level_mae_difference():
    actual = np.array([10, 20, 30, 40], dtype=float)
    better = actual + 1
    worse = actual + 3
    result = paired_bootstrap_mae(actual, better, worse, samples=1000, seed=3)
    assert result["mae_difference_a_minus_b"] == -2.0
    assert result["mae_difference_95_ci"] == [-2.0, -2.0]
    assert result["bootstrap_samples"] == 1000
