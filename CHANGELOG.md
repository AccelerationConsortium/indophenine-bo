# Changelog

All notable changes to this project will be documented in this file.

## [0.1.1] - 2025-08-21

- Renamed Excel files to `training_data_round1.xlsx` and `training_data_round2.xlsx` and updated references in notebooks.
- Updated `ax_optimisation.ipynb` to use a custom GenerationStrategy that skips Sobol and uses `BOTORCH_MODULAR` directly.

## [0.1.2] - 2025-08-21

- Migrated training datasets from Excel to CSV: added `training_data_round1.csv` and `training_data_round2.csv`.
- Updated `ax_optimisation.ipynb` and `baybe.ipynb` to load data via `pandas.read_csv`.
- Removed legacy `.xlsx` files from the repository.
- Created a local Python virtual environment (`.venv`) and installed `pandas`/`openpyxl` to support one-time conversion.
 - Added `environment.yml` for reproducible Conda-based setup (python 3.13, core scientific stack, and pip extras for Ax/BoTorch/BayBE).

### Patch
- Fixed a misspelt CSV header: `bis:mono cocnentration ` -> `bis:mono concentration` in both CSV files.

## [0.1.3] - 2025-08-26

- Updated `ax_optimisation.ipynb` to enforce a composition constraint (isatin + edot <= 5.0 mL) by removing `toluene` from Ax parameters and computing it as `5.0 - (isatin + edot)` after generation.
- Switched Ax to a BoTorch-only GenerationStrategy (BOTORCH_MODULAR with no Sobol warmup) and batched `get_next_trials`.
- Replaced the post-generation volume filtering section with constraint-backed generation and updated the explanatory markdown accordingly.
