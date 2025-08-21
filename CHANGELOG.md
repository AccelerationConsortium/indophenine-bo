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

## [0.1.3] - 2025-08-21

- Restored a robust `process_data` function to standardise CSV columns, fix the legacy "bis:mono concentration" typo, drop unnamed columns, and convert time to hours.
- Switched the Ax optimisation from post-generation volume filtering to an explicit composition constraint with hidden toluene:
	- Removed `toluene` from Ax parameters; added `isatin + edot <= 5.0` constraint.
	- Computed `toluene = 5.0 − (isatin + edot)` for historical data and suggested trials.
- Updated the notebook markdown note to "Composition Constraint Note" to reflect the new approach.
- Added `environment.yml` and pinned `ax-platform<1` in pip dependencies for compatibility.
