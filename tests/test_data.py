"""Regression tests for C-MAPSS parsing and sequence preparation."""

import numpy as np
import pandas as pd
import pytest

from cmapss_rul.data import (
    FEATURE_COLUMNS,
    RAW_COLUMNS,
    engine_split,
    fit_normalizer,
    load_table,
    make_windows,
    regression_metrics,
)


def sample_frame(engine_lengths=(3, 5, 4)):
    rows = []
    for unit, length in enumerate(engine_lengths, start=1):
        for cycle in range(1, length + 1):
            # Distinct and finite values make ordering/normalization errors visible.
            rows.append([unit, cycle, 0.1, 0.2, 0.3] + [float(unit * 10 + cycle)] * 21)
    frame = pd.DataFrame(rows, columns=RAW_COLUMNS)
    frame["rul"] = frame.groupby("unit")["cycle"].transform("max") - frame["cycle"]
    return frame


def test_load_table_accepts_26_whitespace_delimited_columns(tmp_path):
    path = tmp_path / "train_FD001.txt"
    path.write_text(" ".join(str(x) for x in range(26)) + "\n")
    frame = load_table(path)
    assert frame.columns.tolist() == RAW_COLUMNS
    assert frame.loc[0, "sensor_21"] == 25


def test_load_table_rejects_wrong_column_count(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("1 2 3\n")
    with pytest.raises(ValueError, match="expected 26"):
        load_table(path)


def test_engine_split_keeps_entire_units_in_one_partition():
    frame = sample_frame()
    train, validation = engine_split(frame, validation_fraction=1 / 3, seed=5)
    assert set(train.unit).isdisjoint(set(validation.unit))
    assert set(train.unit) | set(validation.unit) == set(frame.unit)
    assert len(validation.unit.unique()) == 1


def test_windows_are_sorted_padded_normalized_and_capped():
    frame = sample_frame((2,))
    mean, std = fit_normalizer(frame)
    x, y, units = make_windows(frame.iloc[::-1], mean, std, window=4, rul_cap=1)
    assert x.shape == (2, 4, len(FEATURE_COLUMNS))
    assert y.tolist() == [1.0, 0.0]
    assert units.tolist() == [1, 1]
    # Earliest sequence repeats the first observation on the left.
    np.testing.assert_allclose(x[0, 0], x[0, 1])
    np.testing.assert_allclose(x[0, 1], x[0, 2])
    # The sensors advance by one unit per cycle; operating settings stay constant.
    np.testing.assert_allclose(x[1, -2, 3:], x[1, -1, 3:] - (1.0 / std[3:]))
    np.testing.assert_allclose(x[1, -2, :3], x[1, -1, :3])


def test_final_only_emits_one_last_cycle_per_engine():
    frame = sample_frame((2, 5, 3))
    mean, std = fit_normalizer(frame)
    x, y, units = make_windows(frame, mean, std, window=3, final_only=True)
    assert x.shape == (3, 3, len(FEATURE_COLUMNS))
    assert units.tolist() == [1, 2, 3]
    assert y.tolist() == [0.0, 0.0, 0.0]


def test_regression_metrics_use_cycle_errors_and_asymmetric_score():
    result = regression_metrics(np.array([10.0, 10.0]), np.array([8.0, 12.0]))
    assert result["mae"] == 2.0
    assert result["rmse"] == 2.0
    expected = np.expm1(2 / 13) + np.expm1(2 / 10)
    assert result["nasa_score"] == pytest.approx(expected)
