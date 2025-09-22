# Changelog

All notable changes to this project will be documented in this file.

## [0.1.9] - 2025-09-22

### Added
- **SAASBO Implementation**: Implemented SaasFullyBayesianSingleTaskGP for scalable Bayesian optimization
- **SurrogateSpec Configuration**: Added surrogate specification with MLL options (num_samples: 256, warmup_steps: 512, thinning: 16)
- **SMOKE_TEST Environment Variable**: Added support for fast testing with reduced trial count (1 trial vs 6)
- **Enhanced Generation Strategy**: Updated to use Models.BOTORCH_MODULAR with custom surrogate specification

### Changed  
- Replaced basic Models.BOTORCH_MODULAR with SAASBO-enhanced generation strategy
- Updated imports to include SaasFullyBayesianSingleTaskGP, SurrogateSpec, and ModelConfig
- Modified n_trials to be conditional based on SMOKE_TEST environment variable

### Technical Details
- Uses `ax-platform==0.5.0` with proper import paths from `ax.models.torch.botorch_modular.surrogate`
- Successfully generates 6 trial suggestions using SAASBO for scalable optimization
- Maintains all existing functionality including composition constraints and historical data attachment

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

## [0.1.4] - 2025-08-29

- Moved historical composition rescaling (4.8–5.2 mL -> exactly 5.0 mL) to the data-load phase via `normalize_composition_to_five()` for clarity and separation of concerns.
- Removed duplicate SMILES block and redundant imports; ensured BoTorch-only GenerationStrategy remains.
- Eliminated in-attach rescaling to avoid double-normalization; now assert exact 5.0 mL at attach time with atol=1e-6.
- Ensured `df_suggestions` is always defined (fallback to generated batch when GPR scoring is disabled).
- Aligned time bound visuals to 5.0 h and silenced stray expression displays to satisfy linters.

## [0.1.3] - 2025-08-21

- Restored a robust `process_data` function to standardise CSV columns, fix the legacy "bis:mono concentration" typo, drop unnamed columns, and convert time to hours.
- Switched the Ax optimisation from post-generation volume filtering to an explicit composition constraint with hidden toluene:
	- Removed `toluene` from Ax parameters; added `isatin + edot <= 5.0` constraint.
	- Computed `toluene = 5.0 − (isatin + edot)` for historical data and suggested trials.
- Updated the notebook markdown note to "Composition Constraint Note" to reflect the new approach.
- Added `environment.yml` and pinned `ax-platform<1` in pip dependencies for compatibility.
