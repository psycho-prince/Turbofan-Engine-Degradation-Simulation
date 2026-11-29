"""Integrity checks for the published grouped-validation result artifact."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_grouped_cv_artifact_covers_each_fd001_training_engine_once():
    result = json.loads((ROOT / "research/results/FD001_5fold_grouped_cv.json").read_text())
    with (ROOT / "research/results/FD001_oof_predictions.csv").open(newline="") as handle:
        predictions = list(csv.DictReader(handle))
    units = [int(row["unit"]) for row in predictions]
    assert result["n_engines"] == 100
    assert len(units) == 100
    assert sorted(units) == list(range(1, 101))
    assert result["official_test_in_this_study"] is False


def test_grouped_cv_paired_mae_interval_favors_lstm_without_bypassing_disclosure():
    result = json.loads((ROOT / "research/results/FD001_5fold_grouped_cv.json").read_text())
    comparison = result["paired_bootstrap_mae"]["lstm_vs_ridge"]
    assert comparison["mae_difference_a_minus_b"] < 0
    assert comparison["mae_difference_95_ci"][1] < 0
    assert "accessed earlier" in result["interpretation"]
