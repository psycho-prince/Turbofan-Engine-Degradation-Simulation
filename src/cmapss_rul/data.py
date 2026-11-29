"""C-MAPSS download, parsing, windowing, and benchmark metrics."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS = ["unit", "cycle", "setting_1", "setting_2", "setting_3"] + [
    f"sensor_{i}" for i in range(1, 22)
]
FEATURE_COLUMNS = RAW_COLUMNS[2:]
DEFAULT_URL = (
    "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip"
)


def download_dataset(destination: Path, url: str = DEFAULT_URL) -> Path:
    """Download original archive and safely extract its nested CMAPSSData.zip."""
    destination.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "cmapss-rul-predictor/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    try:
        outer = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile as exc:
        raise RuntimeError("Downloaded file is not a ZIP archive; check source availability.") from exc

    with outer:
        inner_name = next((n for n in outer.namelist() if n.endswith("CMAPSSData.zip")), None)
        if inner_name is None:
            raise RuntimeError("Expected nested CMAPSSData.zip was not found in NASA archive.")
        inner_bytes = outer.read(inner_name)
    target = destination / "CMAPSSData"
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as archive:
        for member in archive.infolist():
            name = Path(member.filename).name
            if member.is_dir() or not name.startswith(("train_FD", "test_FD", "RUL_FD")):
                continue
            if Path(name).name != name:
                raise RuntimeError(f"Unsafe archive member: {member.filename}")
            (target / name).write_bytes(archive.read(member))
    return target


def load_table(path: Path) -> pd.DataFrame:
    """Read the space-delimited 26-column source files, which have no header."""
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(RAW_COLUMNS):
        raise ValueError(f"{path} has {frame.shape[1]} columns; expected 26.")
    frame.columns = RAW_COLUMNS
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError(f"{path} contains missing or non-finite values.")
    return frame


def load_training(data_dir: Path, subset: str) -> pd.DataFrame:
    frame = load_table(data_dir / f"train_{subset}.txt")
    frame["rul"] = frame.groupby("unit")["cycle"].transform("max") - frame["cycle"]
    return frame


def engine_split(frame: pd.DataFrame, validation_fraction: float = 0.2, seed: int = 42):
    """Deterministically partition whole engines, never individual time rows."""
    units = np.array(sorted(frame["unit"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(units)
    n_validation = max(1, int(round(len(units) * validation_fraction)))
    validation_ids = set(units[:n_validation])
    train = frame[~frame["unit"].isin(validation_ids)].copy()
    validation = frame[frame["unit"].isin(validation_ids)].copy()
    return train, validation


def fit_normalizer(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    values = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    mean, std = values.mean(axis=0), values.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean, std


def make_windows(
    frame: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
    window: int = 30,
    rul_cap: float = 125.0,
    final_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build left-padded, fixed-size windows and capped labels for each engine."""
    if window < 1:
        raise ValueError("window must be positive")
    sequences, targets, units = [], [], []
    for unit, group in frame.groupby("unit", sort=True):
        group = group.sort_values("cycle")
        values = group[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        values = (values - mean) / std
        if "rul" in group:
            labels = group["rul"].to_numpy(dtype=np.float32)
        elif final_only:
            # Official test and inference histories do not contain row-level labels.
            labels = np.zeros(len(group), dtype=np.float32)
        else:
            raise ValueError("Training windows require a 'rul' target column.")
        ends = [len(values) - 1] if final_only else range(len(values))
        for end in ends:
            start = max(0, end - window + 1)
            sample = values[start : end + 1]
            if len(sample) < window:
                sample = np.concatenate(
                    [np.repeat(sample[:1], window - len(sample), axis=0), sample], axis=0
                )
            sequences.append(sample)
            targets.append(min(float(labels[end]), rul_cap))
            units.append(int(unit))
    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(units, dtype=np.int64),
    )


def load_official_test(data_dir: Path, subset: str) -> tuple[pd.DataFrame, np.ndarray]:
    frame = load_table(data_dir / f"test_{subset}.txt")
    labels = pd.read_csv(data_dir / f"RUL_{subset}.txt", sep=r"\s+", header=None).iloc[:, 0]
    if len(labels) != frame["unit"].nunique():
        raise ValueError("RUL labels do not match the number of test engines.")
    return frame, labels.to_numpy(dtype=np.float32)


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)
    score = np.where(error < 0, np.expm1(-error / 13.0), np.expm1(error / 10.0)).sum()
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "nasa_score": float(score),
    }
