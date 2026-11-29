"""Command line interface for C-MAPSS RUL experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .baseline import evaluate_validation_baselines
from .data import (
    FEATURE_COLUMNS,
    download_dataset,
    engine_split,
    fit_normalizer,
    load_official_test,
    load_table,
    load_training,
    make_windows,
    regression_metrics,
)
from .model import RULLSTM, predict, seed_everything, train_epoch


def _paths(args):
    return Path(args.data_dir), Path(args.output_dir)


def command_download(args):
    path = download_dataset(Path(args.data_dir))
    print(f"Dataset extracted to {path}")


def command_baseline(args):
    data_dir = Path(args.data_dir)
    full = load_training(data_dir / "CMAPSSData", args.subset)
    train_frame, validation_frame = engine_split(
        full, args.validation_fraction, args.seed
    )
    metrics = evaluate_validation_baselines(
        train_frame,
        validation_frame,
        window=args.window,
        rul_cap=args.rul_cap,
        ridge_alpha=args.ridge_alpha,
    )
    print(json.dumps({"seed": args.seed, "subset": args.subset, "validation": metrics}, indent=2))


def command_train(args):
    data_dir, output_dir = _paths(args)
    seed_everything(args.seed)
    full = load_training(data_dir / "CMAPSSData", args.subset)
    train_frame, val_frame = engine_split(full, args.validation_fraction, args.seed)
    mean, std = fit_normalizer(train_frame)
    x_train, y_train, _ = make_windows(train_frame, mean, std, args.window, args.rul_cap)
    x_val, y_val, _ = make_windows(val_frame, mean, std, args.window, args.rul_cap)
    if args.max_train_windows and len(x_train) > args.max_train_windows:
        indices = np.random.default_rng(args.seed).choice(
            len(x_train), args.max_train_windows, replace=False
        )
        x_train, y_train = x_train[indices], y_train[indices]

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = RULLSTM(hidden_size=args.hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    run_dir = output_dir / args.subset
    run_dir.mkdir(parents=True, exist_ok=True)
    best_mae, best_path = float("inf"), run_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loader, optimizer, device)
        val_pred = np.maximum(predict(model, x_val, device), 0)
        metrics = regression_metrics(y_val, val_pred)
        print(f"epoch={epoch:03d} train_mse={loss:.3f} val_mae={metrics['mae']:.3f} val_rmse={metrics['rmse']:.3f}")
        if metrics["mae"] < best_mae:
            best_mae = metrics["mae"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "mean": mean,
                    "std": std,
                    "window": args.window,
                    "rul_cap": args.rul_cap,
                    "hidden_size": args.hidden_size,
                    "input_columns": FEATURE_COLUMNS,
                    "subset": args.subset,
                    "seed": args.seed,
                    "best_epoch": epoch,
                    "validation_metrics": metrics,
                },
                best_path,
            )
    print(f"Best checkpoint: {best_path} (validation MAE={best_mae:.3f})")


def _load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = RULLSTM(hidden_size=checkpoint["hidden_size"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def command_evaluate(args):
    data_dir = Path(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, checkpoint = _load_model(Path(args.checkpoint), device)
    frame, official_rul = load_official_test(data_dir / "CMAPSSData", checkpoint["subset"])
    x_test, _, _ = make_windows(
        frame, checkpoint["mean"], checkpoint["std"], checkpoint["window"], checkpoint["rul_cap"], final_only=True
    )
    pred = np.maximum(predict(model, x_test, device), 0)
    metrics = regression_metrics(official_rul, pred)
    print(json.dumps({**metrics, "engines": len(pred)}, indent=2))


def command_predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, checkpoint = _load_model(Path(args.checkpoint), device)
    frame = pd.read_csv(args.input_csv)
    missing = sorted(set(FEATURE_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Input CSV is missing feature columns: {', '.join(missing)}")
    frame = frame.copy()
    frame["unit"] = 1
    frame["cycle"] = np.arange(1, len(frame) + 1)
    frame["rul"] = 0.0
    x, _, _ = make_windows(frame, checkpoint["mean"], checkpoint["std"], checkpoint["window"], checkpoint["rul_cap"], final_only=True)
    estimate = max(0.0, float(predict(model, x, device)[0]))
    print(json.dumps({"predicted_rul_cycles": round(estimate, 2), "subset": checkpoint["subset"]}, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(prog="cmapss-rul", description="Train and evaluate an LSTM on NASA C-MAPSS.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    download = subparsers.add_parser("download", help="Download and extract the NASA data archive.")
    download.add_argument("--data-dir", default="data/raw")
    download.add_argument("--subset", choices=[f"FD{i:03d}" for i in range(1, 5)], default="FD001")
    download.set_defaults(func=command_download)

    baseline = subparsers.add_parser("baseline", help="Score non-sequential models on held-out engines.")
    baseline.add_argument("--subset", choices=[f"FD{i:03d}" for i in range(1, 5)], default="FD001")
    baseline.add_argument("--data-dir", default="data/raw")
    baseline.add_argument("--window", type=int, default=30)
    baseline.add_argument("--rul-cap", type=float, default=125.0)
    baseline.add_argument("--validation-fraction", type=float, default=0.2)
    baseline.add_argument("--ridge-alpha", type=float, default=100.0)
    baseline.add_argument("--seed", type=int, default=42)
    baseline.set_defaults(func=command_baseline)

    train = subparsers.add_parser("train", help="Fit an LSTM and save the best validation checkpoint.")
    train.add_argument("--subset", choices=[f"FD{i:03d}" for i in range(1, 5)], default="FD001")
    train.add_argument("--data-dir", default="data/raw")
    train.add_argument("--output-dir", default="artifacts")
    train.add_argument("--window", type=int, default=30)
    train.add_argument("--rul-cap", type=float, default=125.0)
    train.add_argument("--epochs", type=int, default=40)
    train.add_argument("--batch-size", type=int, default=256)
    train.add_argument("--hidden-size", type=int, default=64)
    train.add_argument("--learning-rate", type=float, default=1e-3)
    train.add_argument("--validation-fraction", type=float, default=0.2)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--max-train-windows", type=int, default=0)
    train.add_argument("--cpu", action="store_true")
    train.set_defaults(func=command_train)

    evaluate = subparsers.add_parser("evaluate", help="Score official test-set final-cycle RUL.")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--data-dir", default="data/raw")
    evaluate.add_argument("--cpu", action="store_true")
    evaluate.set_defaults(func=command_evaluate)

    prediction = subparsers.add_parser("predict", help="Predict the current RUL from an engine CSV.")
    prediction.add_argument("--checkpoint", required=True)
    prediction.add_argument("--input-csv", required=True)
    prediction.add_argument("--cpu", action="store_true")
    prediction.set_defaults(func=command_predict)
    return parser


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
