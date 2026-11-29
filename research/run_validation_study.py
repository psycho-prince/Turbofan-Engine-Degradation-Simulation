"""Run repeated engine-held-out FD001 LSTM and simple-baseline comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cmapss_rul.baseline import evaluate_validation_baselines
from cmapss_rul.data import engine_split, load_training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/validation-study"))
    parser.add_argument("--subset", default="FD001")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--rul-cap", type=float, default=125.0)
    parser.add_argument("--ridge-alpha", type=float, default=100.0)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    raw_dir = args.data_dir / "CMAPSSData" if (args.data_dir / "CMAPSSData").exists() else args.data_dir
    frame = load_training(raw_dir, args.subset)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in args.seeds:
        train_frame, validation_frame = engine_split(frame, seed=seed)
        baseline = evaluate_validation_baselines(
            train_frame,
            validation_frame,
            window=args.window,
            rul_cap=args.rul_cap,
            ridge_alpha=args.ridge_alpha,
        )
        run_dir = args.output_dir / f"seed-{seed}"
        command = [
            sys.executable,
            "-m",
            "cmapss_rul",
            "train",
            "--subset",
            args.subset,
            "--data-dir",
            str(args.data_dir),
            "--output-dir",
            str(run_dir),
            "--window",
            str(args.window),
            "--rul-cap",
            str(args.rul_cap),
            "--epochs",
            str(args.epochs),
            "--seed",
            str(seed),
        ]
        if args.cpu:
            command.append("--cpu")
        environment = os.environ.copy()
        environment.setdefault("OMP_NUM_THREADS", "2")
        environment.setdefault("MKL_NUM_THREADS", "2")
        subprocess.run(command, check=True, env=environment)
        checkpoint_path = run_dir / args.subset / "best.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        record = {
            "seed": seed,
            "subset": args.subset,
            "best_epoch": int(checkpoint.get("best_epoch", args.epochs)),
            "validation_engines": sorted(int(unit) for unit in validation_frame.unit.unique()),
            "epochs_requested": args.epochs,
            "batch_size": 256,
            "hidden_size": 64,
            "learning_rate": 0.001,
            "optimizer": "AdamW",
            "loss": "MSE",
            "window": args.window,
            "rul_cap": args.rul_cap,
            "ridge_alpha": args.ridge_alpha,
            "lstm": checkpoint["validation_metrics"],
            "baselines": baseline,
        }
        records.append(record)
        print(json.dumps(record, indent=2), flush=True)

    methods = {"lstm": lambda record: record["lstm"]}
    for baseline_name in ("training_median", "ridge_endpoint_summary"):
        methods[baseline_name] = lambda record, name=baseline_name: record["baselines"][name]
    summary = {}
    for method, getter in methods.items():
        summary[method] = {}
        for metric in ("mae", "rmse", "nasa_score"):
            values = np.asarray([getter(record)[metric] for record in records], dtype=float)
            summary[method][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "per_seed": values.tolist(),
            }
    data_checksums = {}
    for filename in (
        f"train_{args.subset}.txt",
        f"test_{args.subset}.txt",
        f"RUL_{args.subset}.txt",
    ):
        path = raw_dir / filename
        if path.exists():
            data_checksums[filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {
        "subset": args.subset,
        "study_command": (
            "python research/run_validation_study.py --data-dir data/raw "
            f"--output-dir artifacts/validation-study --epochs {args.epochs} "
            + "--seeds " + " ".join(str(seed) for seed in args.seeds)
            + (" --cpu" if args.cpu else "")
        ),
        "split_protocol": "seeded 80/20 engine-level holdout; train-only normalization",
        "official_test_in_this_study": False,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "data_sha256": data_checksums,
        "records": records,
        "summary": summary,
    }
    output = args.output_dir / "summary.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Validation summary written to {output}")


if __name__ == "__main__":
    main()
