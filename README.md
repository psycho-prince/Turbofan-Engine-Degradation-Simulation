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
- Repeated engine-held-out validation study with a median baseline and regularized ridge baseline.
- Research notes that distinguish validated comparisons from smoke checks and exposed test data.

## Quick start

Python 3.10+ is recommended. Install PyTorch appropriate for your CPU/GPU from [pytorch.org](https://pytorch.org/get-started/locally/), then install the project:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -e '.[dev]'

python -m cmapss_rul download --subset FD001
python -m cmapss_rul train --subset FD001 --epochs 40
python -m cmapss_rul evaluate --subset FD001 --checkpoint artifacts/FD001/best.pt
python -m cmapss_rul baseline --subset FD001 --seed 42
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

### Dataset actually used

The archive from the [NASA Prognostics Center of Excellence repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) was downloaded from the [exact archive URL you provided](https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip) on **2026-11-29**. The archive contains FD001–FD004; the training and validation experiments reported here use **FD001** only.

| FD001 file | Rows | SHA-256 |
|---|---:|---|
| `train_FD001.txt` | 20,631 | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` |
| `test_FD001.txt` | 13,096 | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| `RUL_FD001.txt` | 100 | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |

Raw data is not checked into this repository. The test files and labels were used once during development to verify the evaluation path, so they are **not an untouched blind test set** for this project. Do not present those smoke-check scores as final test performance.

Read [Dataset specification](docs/DATASET.md), [Methodology](docs/METHODOLOGY.md), and [Research notes](research/NOTES.md) before interpreting results. Dataset source and citation details are in [SOURCES.md](SOURCES.md).

## Scientific validation

The primary result is a **five-fold engine-grouped cross-validation** over all 100 FD001 training engines. Each engine appears in exactly one held-out fold. For each held-out engine, its observed history is cut at a seeded random point between 50% and 95% of its trajectory; the remaining cycles define endpoint RUL. Models train on the other 80 engines. Normalization is fit only on training engines, and the LSTM checkpoint is selected by capped validation-endpoint MAE with early stopping.

| Model | Out-of-fold MAE (cycles) | Out-of-fold RMSE (cycles) | Asymmetric score (sum) |
|---|---:|---:|---:|
| LSTM (32 hidden units, 2 layers) | **10.31** | **13.81** | **349.2** |
| Ridge on endpoint/window summaries | 18.45 | 22.06 | 1,404.8 |
| Training-label median | 44.83 | 51.50 | 102,126.8 |

Across 100 paired held-out engine predictions, the LSTM reduced MAE by **8.14 cycles** versus ridge. A 5,000-resample paired engine bootstrap gave a 95% interval of **−10.50 to −5.75 cycles** for LSTM minus ridge MAE. This interval is conditional on these fitted fold models; it does not include retraining, hyperparameter-selection, or dataset uncertainty.

This is meaningful internal validation, not a final operational claim. Validation censor points are synthetically sampled and may not match the official test censoring process. Only FD001 is covered. The official test labels were accessed earlier during integration debugging, so the official test set is not blind for this project and no official test score is reported as confirmatory. See the [full protocol and per-engine predictions](research/results/FD001_5fold_grouped_cv.json) and [OOF prediction table](research/results/FD001_oof_predictions.csv). The earlier three-seed row-level study is retained as exploratory in [`research/results/FD001_validation_3seed_5epoch.json`](research/results/FD001_validation_3seed_5epoch.json).

## Tests

Run the preprocessing, sequence, split, baseline, metric, and model regression suite with:

```bash
python -m pytest -q
```

Reproduce the five-fold study (CPU example):

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python research/run_grouped_cv.py \
  --data-dir data/raw \
  --output-dir artifacts/grouped-cv \
  --subset FD001 --folds 5 --seed 42 \
  --epochs 20 --patience 5 --hidden-size 32 --batch-size 256 \
  --censor-low 0.5 --censor-high 0.95 --bootstrap-samples 5000 --cpu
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

## Search tags

#NASA #CMAPSS #Turbofan #PredictiveMaintenance #RemainingUsefulLife #RULPrediction #Prognostics #LSTM #PyTorch #TimeSeries #MachineLearning #ConditionMonitoring #Aerospace #Python
