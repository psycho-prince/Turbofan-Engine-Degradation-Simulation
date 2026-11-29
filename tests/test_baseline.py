"""Tests for baseline feature engineering and ridge fitting."""

import numpy as np
import pytest

from cmapss_rul.baseline import ridge_predict, summarize_windows


def test_summary_features_combine_endpoint_mean_and_change():
    windows = np.arange(2 * 3 * 2, dtype=np.float32).reshape(2, 3, 2)
    summary = summarize_windows(windows)
    assert summary.shape == (2, 6)
    np.testing.assert_allclose(summary[0, :2], windows[0, -1])
    np.testing.assert_allclose(summary[0, 2:4], windows[0].mean(axis=0))
    np.testing.assert_allclose(summary[0, 4:], windows[0, -1] - windows[0, 0])


def test_ridge_predictions_are_finite_and_nonnegative():
    rng = np.random.default_rng(3)
    train = rng.normal(size=(80, 5, 4)).astype(np.float32)
    target = np.maximum(10 + train[:, -1, 0] * 4, 0)
    test = rng.normal(size=(12, 5, 4)).astype(np.float32)
    prediction = ridge_predict(train, target, test, alpha=10.0)
    assert prediction.shape == (12,)
    assert np.isfinite(prediction).all()
    assert (prediction >= 0).all()


def test_ridge_rejects_negative_regularization():
    with pytest.raises(ValueError, match="non-negative"):
        ridge_predict(np.zeros((1, 2, 1)), np.zeros(1), np.zeros((1, 2, 1)), alpha=-1)
