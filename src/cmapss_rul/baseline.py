"""Transparent non-sequential baselines for engine-level RUL validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import fit_normalizer, make_windows, regression_metrics


def summarize_windows(windows: np.ndarray) -> np.ndarray:
    """Represent each window by endpoint, mean, and first-to-last change."""
    return np.concatenate(
        [windows[:, -1, :], windows.mean(axis=1), windows[:, -1, :] - windows[:, 0, :]],
        axis=1,
    )


def ridge_predict(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, alpha: float = 100.0) -> np.ndarray:
    """Fit closed-form ridge regression with training-only standardization."""
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    train_features = summarize_windows(train_x).astype(np.float64)
    test_features = summarize_windows(test_x).astype(np.float64)
    x_mean = train_features.mean(axis=0)
    x_std = train_features.std(axis=0)
    x_std[x_std < 1e-8] = 1.0
    train_features = (train_features - x_mean) / x_std
    test_features = (test_features - x_mean) / x_std
    y_mean = float(train_y.mean())
    centered_y = train_y.astype(np.float64) - y_mean
    weights = np.linalg.solve(
        train_features.T @ train_features + alpha * np.eye(train_features.shape[1]),
        train_features.T @ centered_y,
    )
    return np.maximum(test_features @ weights + y_mean, 0.0).astype(np.float32)


def evaluate_validation_baselines(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    window: int = 30,
    rul_cap: float = 125.0,
    ridge_alpha: float = 100.0,
) -> dict[str, dict[str, float]]:
    """Score a median predictor and ridge model on held-out validation engines."""
    mean, std = fit_normalizer(train_frame)
    train_x, train_y, _ = make_windows(train_frame, mean, std, window, rul_cap)
    val_x, val_y, _ = make_windows(validation_frame, mean, std, window, rul_cap)
    median_prediction = np.full_like(val_y, np.median(train_y))
    ridge_prediction = ridge_predict(train_x, train_y, val_x, ridge_alpha)
    return {
        "training_median": regression_metrics(val_y, median_prediction),
        "ridge_endpoint_summary": regression_metrics(val_y, ridge_prediction),
    }
