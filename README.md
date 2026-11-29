<div align="center">

# `psycho-prince/Turbofan-Engine-Degradation-Simulation`

### NASA C-MAPSS · LSTM Remaining Useful Life (RUL) Predictor

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Model-PyTorch%20LSTM-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Data-NASA%20C--MAPSS-0B3D91)](https://data.nasa.gov/dataset/c-mapss-aircraft-engine-simulator-data)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)
[![PR](https://img.shields.io/badge/Project-Research%20Baseline-orange)](research/NOTES.md)

```text
                    .--------------------------------------.
              ______|                                      |______
         ____/      |   INLET       COMPRESSOR   COMBUSTOR  |      \____
        /           |    >>>           >>>         (###)    |           \
       |  [FAN]=====|=====[HPC]========[HPT]=======[LPT]====|===> THRUST |
        \__________|______________________________________|___________/
                               ||  ||
                         sensor sequence
                       [s1 ... s21]  + settings
                               ||
                               \/
                    +-----------------------+
                    |  LSTM  ->  RUL cycles |
                    +-----------------------+
```

**Estimate how many simulated operating cycles remain before engine failure.**

</div>

> **Research/learning only.** C-MAPSS is simulated engine data. This model is not validated or certified for aircraft maintenance, flight safety, or operational decisions.

## What’s inside

- Reproducible PyTorch LSTM baseline for NASA C-MAPSS subsets FD001–FD004.
- Downloader for the original archive; raw data stays out of Git.
- Engine-level train/validation split to prevent windows from the same engine leaking across partitions.
- Train-only feature normalization, fixed-length sequence windows, and a configurable capped RUL target.
- Official final-cycle scoring with MAE, RMSE, and the asymmetric NASA score.
- CLI for download, training, evaluation, and prediction from an engine CSV.
- Research notes and explicit limitations; **no benchmark results are claimed until a run is recorded**.

## Quick start

Python 3.10+ is recommended. Install PyTorch appropriate for your CPU/GPU from [pytorch.org](https://pytorch.org/get-started/locally/), then install the project:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install -e '.[dev]'

python -m cmapss_rul download --subset FD001
python -m cmapss_rul train --subset FD001 --epochs 40
python -m cmapss_rul evaluate --subset FD001 --checkpoint artifacts/FD001/best.pt
```

The trainer selects CUDA automatically when available. For a quick smoke run, use `--epochs 1 --max-train-windows 256`. The LSTM uses a Softplus output so RUL estimates stay positive.

## Predict an engine’s current RUL

Provide a CSV with chronological rows and columns `setting_1`, `setting_2`, `setting_3`, and `sensor_1` through `sensor_21`:

```bash
python -m cmapss_rul predict \
  --checkpoint artifacts/FD001/best.pt \
  --input-csv examples/engine_history.csv
```

The command uses the latest window from the CSV and prints an estimated non-negative RUL in cycles. `unit` and `cycle` columns are optional and are not model inputs.

## Data and method

C-MAPSS rows have 26 values: engine ID, cycle, 3 operating settings, and 21 sensor channels. The model consumes settings plus sensors (24 features). Training RUL is calculated from each run-to-failure trajectory and capped at 125 cycles by default. The official test trajectories end before failure and include final-cycle RUL labels.

Read [Dataset specification](docs/DATASET.md), [Methodology](docs/METHODOLOGY.md), and [Research notes](research/NOTES.md) before interpreting results. Dataset source and citation details are in [SOURCES.md](SOURCES.md).

## Tests

Run the preprocessing, sequence, split, and metric regression suite with:

```bash
python -m pytest -q
```

## Repository map

```text
src/cmapss_rul/   data ingestion, LSTM, training, evaluation, CLI
research/         source-linked notes and experiment log
docs/             dataset definition and modeling protocol
tests/            preprocessing and metric regression tests
```

## Reproducibility and safety

Keep raw archives, model checkpoints, and operational data out of Git. Report the subset, seed, command, environment, engine split, and all metrics with any result. Never tune repeatedly against the official test set and describe it as an untouched evaluation. Read [SECURITY.md](SECURITY.md) and [CONTRIBUTING.md](CONTRIBUTING.md) before proposing changes.

## Citation

A. Saxena and K. Goebel (2008), “Turbofan Engine Degradation Simulation Data Set,” NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA. The dataset is simulated and is not a record of in-service aircraft measurements.
