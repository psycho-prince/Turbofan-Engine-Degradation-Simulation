# Turbofan Engine Failure Predictor

A reproducible PyTorch LSTM baseline for estimating **remaining useful life (RUL)** from NASA's simulated C-MAPSS turbofan engine data. The project starts with subset **FD001** and includes data acquisition, leakage-aware engine-level validation, training, official test-set scoring, and a single-engine prediction command.

> This is a research/learning demonstration using simulated data. It is not certified for aircraft maintenance, flight safety, or operational decisions.

## What it does

- Downloads and extracts the original C-MAPSS archive without committing the data.
- Parses each row as engine ID, cycle, 3 operating settings, and 21 sensors.
- Creates capped RUL targets (`min(cycles_to_failure, 125)`) for training.
- Builds fixed-length temporal windows and trains a two-layer LSTM regressor.
- Splits training engines by ID for validation, preventing windows from one engine appearing in both partitions.
- Evaluates final-cycle predictions on the official test trajectories using MAE, RMSE, and the asymmetric NASA scoring function.

## Quick start

Python 3.10+ is recommended. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install -e '.[dev]'
python -m cmapss_rul download --subset FD001
python -m cmapss_rul train --subset FD001 --epochs 40
python -m cmapss_rul evaluate --subset FD001 --checkpoint artifacts/FD001/best.pt
```

Training can use a CUDA device automatically when available. For a quick smoke run, reduce `--epochs` and `--max-train-windows`.

## Data layout

The downloader places source files in `data/raw/`:

```text
data/raw/CMAPSSData/
├── train_FD001.txt
├── test_FD001.txt
└── RUL_FD001.txt
```

To use a manually downloaded copy, extract the three relevant files into that directory. Raw data and model artifacts are excluded from Git.

## Commands

```bash
python -m cmapss_rul download --subset FD001
python -m cmapss_rul train --subset FD001 --window 30 --rul-cap 125 --epochs 40
python -m cmapss_rul evaluate --subset FD001 --checkpoint artifacts/FD001/best.pt
python -m cmapss_rul predict --checkpoint artifacts/FD001/best.pt --input-csv path/to/engine.csv
```

`input-csv` must contain chronologically ordered rows with `setting_1..3` and `sensor_1..21`. It may also contain `unit` and `cycle`; those columns are ignored as features. The model uses only the latest `window` rows and reports a non-negative RUL estimate.

## Project map

- `src/cmapss_rul/data.py` — archive handling, parsing, target construction, windows, metrics.
- `src/cmapss_rul/model.py` — LSTM architecture and train/evaluation loops.
- `src/cmapss_rul/cli.py` — downloader, training, evaluation, and prediction commands.
- `docs/` — data specification, methodology, and limitations.
- `research/` — source-linked research notes and experiment log template.

See [Methodology](docs/METHODOLOGY.md), [Dataset specification](docs/DATASET.md), [Research notes](research/NOTES.md), and [Contributing](CONTRIBUTING.md).

## Citation and provenance

Dataset citation: A. Saxena and K. Goebel (2008), “Turbofan Engine Degradation Simulation Data Set,” NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA. See [SOURCES.md](SOURCES.md) for source links and the project paper citation.

The dataset is simulated, not in-service aircraft telemetry. The repository does not redistribute the data. Check the source page for current terms and availability before use.
