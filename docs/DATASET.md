# Dataset specification

## Source

The project uses NASA's **Turbofan Engine Degradation Simulation Data Set**, generated using the Commercial Modular Aero-Propulsion System Simulation (C-MAPSS). The NASA Open Data record describes simulated turbofan degradation over flight cycles. The original archive is linked from NASA's Prognostics Center of Excellence dataset listing and mirrored at the archive URL in the downloader.

The four subsets FD001–FD004 vary in operating-condition count and simulated fault modes. Each raw row contains 26 values: engine/unit identifier, cycle, three operational settings, and 21 sensor measurements. Training trajectories run to failure; test trajectories are truncated and paired with final-cycle RUL labels.

| Subset | Operating conditions | Simulated fault modes | Typical use |
|---|---:|---|---|
| FD001 | 1 | HPC degradation | Single-regime baseline |
| FD002 | 6 | HPC degradation | Operating-condition variation |
| FD003 | 1 | HPC and fan degradation | Multiple fault modes |
| FD004 | 6 | HPC and fan degradation | Combined variation |

Check the NASA source for current data availability. The downloaded zip may contain a nested `CMAPSSData.zip`; the downloader handles that structure and extracts only the expected text files.

## Features and target

The model input includes the three operating settings and all 21 sensor readings (24 numeric features total). Unit ID and cycle index are used for grouping and ordering and are not model inputs. The training target at cycle `t` is `last_cycle(unit) - t`, capped at 125 cycles by default. The cap makes early-life target values less extreme; change it only as a documented experiment.

For the official test score, the input is each test engine's last observed sequence. The supplied `RUL_FDxxx.txt` values are the ground truth at those final observed cycles. They are not used to fit the model or preprocessing.

## License and data handling

This repository does not include the NASA data archive. The NASA catalog record does not state a dataset license in the metadata available during project preparation. Users are responsible for checking current source terms before reuse or redistribution. The software license applies to project code only, not the dataset.
