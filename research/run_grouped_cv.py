"""Five-fold engine-grouped RUL study with censored validation endpoints."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from cmapss_rul.baseline import ridge_predict
from cmapss_rul.data import (
    FEATURE_COLUMNS,
    fit_normalizer,
    load_training,
    make_windows,
    regression_metrics,
)
from cmapss_rul.model import RULLSTM, predict, seed_everything, train_epoch
from cmapss_rul.validation import grouped_engine_folds, paired_bootstrap_mae


def make_validation_endpoints(frame, units, rng, low_fraction, high_fraction):
    partial_trajectories = []
    actual_rul = []
    cutoffs = {}
    for unit in units:
        group = frame[frame.unit == unit].sort_values("cycle").copy()
        failure_cycle = int(group.cycle.max())
        fraction = float(rng.uniform(low_fraction, high_fraction))
        cutoff = max(1, min(failure_cycle, int(np.floor(failure_cycle * fraction))))
        partial = group[group.cycle <= cutoff].copy()
        partial["rul"] = failure_cycle - partial.cycle
        partial_trajectories.append(partial)
        actual_rul.append(failure_cycle - cutoff)
        cutoffs[int(unit)] = {"observed_cycle": cutoff, "failure_cycle": failure_cycle, "fraction": fraction}
    return pd.concat(partial_trajectories, ignore_index=True), np.asarray(actual_rul, dtype=np.float32), cutoffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/grouped-cv"))
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--rul-cap", type=float, default=125.0)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--ridge-alpha", type=float, default=100.0)
    parser.add_argument("--censor-low", type=float, default=0.5)
    parser.add_argument("--censor-high", type=float, default=0.95)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if not 0 < args.censor_low < args.censor_high <= 1:
        parser.error("censor fractions must satisfy 0 < low < high <= 1")

    data_root = args.data_dir / "CMAPSSData" if (args.data_dir / "CMAPSSData").exists() else args.data_dir
    frame = load_training(data_root, args.subset)
    folds = grouped_engine_folds(frame.unit.unique(), args.folds, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records, all_predictions = [], []
    started = time.time()

    for fold_index, validation_units in enumerate(folds):
        validation_units = np.sort(validation_units)
        fold_seed = args.seed + fold_index
        seed_everything(fold_seed)
        validation_set = set(int(unit) for unit in validation_units)
        train_frame = frame[~frame.unit.isin(validation_set)].copy()
        endpoint_frame, actual_rul, cutoffs = make_validation_endpoints(
            frame,
            validation_units,
            np.random.default_rng(args.seed * 10_000 + fold_index),
            args.censor_low,
            args.censor_high,
        )
        mean, std = fit_normalizer(train_frame)
        train_x, train_y, _ = make_windows(train_frame, mean, std, args.window, args.rul_cap)
        val_x, val_y_capped, val_units = make_windows(
            endpoint_frame, mean, std, args.window, args.rul_cap, final_only=True
        )
        median_pred = np.full(len(val_units), np.median(train_y), dtype=np.float32)
        ridge_pred = ridge_predict(train_x, train_y, val_x, args.ridge_alpha)

        model = RULLSTM(hidden_size=args.hidden_size).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
            batch_size=args.batch_size,
            shuffle=True,
        )
        best_mae, best_epoch, best_state, wait = float("inf"), 0, None, 0
        for epoch in range(1, args.epochs + 1):
            train_mse = train_epoch(model, loader, optimizer, device)
            val_pred = predict(model, val_x, device)
            selection_mae = float(np.mean(np.abs(np.minimum(val_pred, args.rul_cap) - val_y_capped)))
            print(
                f"fold={fold_index + 1}/{args.folds} epoch={epoch:02d} "
                f"train_mse={train_mse:.2f} val_capped_mae={selection_mae:.2f}",
                flush=True,
            )
            if selection_mae < best_mae:
                best_mae, best_epoch, wait = selection_mae, epoch, 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                wait += 1
                if wait >= args.patience:
                    break
        model.load_state_dict(best_state)
        lstm_pred = predict(model, val_x, device)
        fold_predictions = {
            "unit": [int(x) for x in val_units],
            "actual_rul": [float(x) for x in actual_rul],
            "lstm_rul": [float(x) for x in lstm_pred],
            "ridge_rul": [float(x) for x in ridge_pred],
            "median_rul": [float(x) for x in median_pred],
        }
        for index, unit in enumerate(fold_predictions["unit"]):
            all_predictions.append(
                {
                    "fold": fold_index + 1,
                    "unit": unit,
                    "cutoff": cutoffs[unit]["observed_cycle"],
                    "failure_cycle": cutoffs[unit]["failure_cycle"],
                    "censor_fraction": cutoffs[unit]["fraction"],
                    "actual_rul": fold_predictions["actual_rul"][index],
                    "lstm_rul": fold_predictions["lstm_rul"][index],
                    "ridge_rul": fold_predictions["ridge_rul"][index],
                    "median_rul": fold_predictions["median_rul"][index],
                }
            )
        fold_record = {
            "fold": fold_index + 1,
            "seed": fold_seed,
            "train_units": sorted(int(unit) for unit in train_frame.unit.unique()),
            "validation_units": sorted(int(unit) for unit in validation_units),
            "best_epoch": best_epoch,
            "epochs_run": epoch,
            "censoring": cutoffs,
            "validation_metrics": {
                "lstm": regression_metrics(actual_rul, lstm_pred),
                "ridge_endpoint_summary": regression_metrics(actual_rul, ridge_pred),
                "training_label_median": regression_metrics(actual_rul, median_pred),
            },
        }
        records.append(fold_record)
        print(json.dumps(fold_record["validation_metrics"], indent=2), flush=True)

    predictions = pd.DataFrame(all_predictions).sort_values("unit")
    actual = predictions.actual_rul.to_numpy()
    method_predictions = {
        "lstm": predictions.lstm_rul.to_numpy(),
        "ridge_endpoint_summary": predictions.ridge_rul.to_numpy(),
        "training_label_median": predictions.median_rul.to_numpy(),
    }
    aggregate = {
        method: regression_metrics(actual, estimates)
        for method, estimates in method_predictions.items()
    }
    bootstrap = {
        "lstm_vs_ridge": paired_bootstrap_mae(
            actual,
            method_predictions["lstm"],
            method_predictions["ridge_endpoint_summary"],
            args.bootstrap_samples,
            args.seed,
        ),
        "lstm_vs_median": paired_bootstrap_mae(
            actual,
            method_predictions["lstm"],
            method_predictions["training_label_median"],
            args.bootstrap_samples,
            args.seed + 1,
        ),
    }
    hashes = {}
    for filename in (f"train_{args.subset}.txt",):
        hashes[filename] = hashlib.sha256((data_root / filename).read_bytes()).hexdigest()
    result = {
        "study": "5-fold engine-grouped cross-validation with simulated pre-failure censoring",
        "subset": args.subset,
        "reproduction_command": (
            "OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python research/run_grouped_cv.py --data-dir data/raw "
            "--output-dir artifacts/grouped-cv "
            f"--subset {args.subset} --folds {args.folds} --seed {args.seed} "
            f"--epochs {args.epochs} --patience {args.patience} "
            f"--hidden-size {args.hidden_size} --batch-size {args.batch_size} "
            f"--censor-low {args.censor_low} --censor-high {args.censor_high} "
            f"--bootstrap-samples {args.bootstrap_samples}"
            + (" --cpu" if args.cpu else "")
        ),
        "official_test_in_this_study": False,
        "n_engines": len(predictions),
        "protocol": {
            "folds": args.folds,
            "seed": args.seed,
            "censor_fraction_range": [args.censor_low, args.censor_high],
            "censor_fraction_seed": "seed * 10000 + fold index",
            "features": FEATURE_COLUMNS,
            "window": args.window,
            "rul_cap": args.rul_cap,
            "lstm_hidden_size": args.hidden_size,
            "lstm_layers": 2,
            "max_epochs": args.epochs,
            "early_stopping_patience": args.patience,
            "batch_size": args.batch_size,
            "optimizer": "AdamW(lr=1e-3, weight_decay=1e-4)",
            "loss": "MSE on capped row-wise RUL",
            "checkpoint_selection": "lowest validation endpoint MAE after capping predictions and targets at the RUL cap",
            "ridge_alpha": args.ridge_alpha,
            "bootstrap_samples": args.bootstrap_samples,
            "bootstrap_unit": "held-out engine; paired resampling",
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "device": str(device),
            "torch_cpu_threads": torch.get_num_threads(),
        },
        "data_sha256": hashes,
        "aggregate_oof_metrics": aggregate,
        "paired_bootstrap_mae": bootstrap,
        "folds_detail": records,
        "limitations": [
            "Validation censor points are synthetically sampled uniformly from 50% to 95% of each training trajectory; this may not match the benchmark test censoring mechanism.",
            "Only FD001 was evaluated; results do not establish transfer to FD002-FD004 or physical engines.",
            "The official FD001 test files were accessed earlier for software integration checks and are not blind for this repository.",
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }
    output_json = args.output_dir / f"{args.subset}_grouped_cv.json"
    output_csv = args.output_dir / f"{args.subset}_oof_predictions.csv"
    output_json.write_text(json.dumps(result, indent=2) + "\n")
    predictions.to_csv(output_csv, index=False)
    print(json.dumps({"aggregate_oof_metrics": aggregate, "paired_bootstrap_mae": bootstrap}, indent=2))
    print(f"Saved {output_json} and {output_csv}")


if __name__ == "__main__":
    main()
