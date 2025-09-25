## [0.1.14] - 2025-09-23

- Added best-so-far trace plot showing cumulative minimum objective value over trials, saved as plots/best_so_far_trace.png
- Modified Ax analysis export to save Plotly cards as both PNG and HTML files under plots/ subdirectory, and open HTML files in browser sequentially for interactive viewing
- Updated all plotting functions to save visualizations to plots/ subdirectory for organized output
- Added webbrowser import to enable automatic opening of Plotly HTML plots in default browser
- Added CSV export of optimization suggestions (df_batch) to suggestions.csv for easy data access and analysis

## [0.1.13] - 2025-09-23

- Added Ax built-in analyses using `client.compute_analyses(display=True)` for comprehensive analysis cards
- Simplified implementation to use Ax's built-in analysis computation instead of manual individual function calls

- Added comprehensive seed setting for reproducibility using random.seed, np.random.seed, torch.manual_seed, and torch.cuda seeds with SEED=42
- Added seed to SAASBO model mll_options for reproducible MCMC sampling
- Modified plotting functions in plotting.py to save visualizations to PNG files (importance_analysis.png, parameter_coverage.png, exploration_visualization.png) instead of displaying interactively, enabling script execution without GUI

## [0.1.11] - 2025-09-23

- Migrated `indophenine_bo.py` to the Ax 1.x `Client` API, including SAAS-only `GenerationStrategy` wiring via `get_next_trials(max_trials=...)`
- Updated historical trial ingestion to use explicit `(mean, sem)` tuples and the new `attach_trial(parameters=...)` signature
- Adjusted suggestion prediction handling to consume `Client.predict` outputs directly (mean plus SEM) and emit derived toluene volumes with tolerance checks
- Verified the upgraded workflow with `SMOKE_TEST=1 python indophenine_bo.py`

## [0.1.10] - 2025-09-22

- Implemented SAASBO (Scalable Acquisition function using Sparse Approximation for Bayesian Optimization) for improved scalability in high-dimensional chemical optimization
- Replaced BOTORCH_MODULAR with Models.SAASBO in the generation strategy for better performance on the 4D parameter space (h2so4, edot, isatin, time)
- SAASBO provides more efficient Bayesian optimization for problems with many parameters compared to standard Gaussian processes

## [0.1.9] - 2025-09-22

- Moved all imports to the top of the file and removed redundant numpy import
- Cleaned up code organization by consolidating all import statements at the beginning

## [0.1.8] - 2025-09-22

- Removed unnecessary train/retrain data splitting and recombination logic
- Simplified data loading to use `df_all` directly for all historical experiments
- Eliminated confusing split-and-concatenate pattern that served no purpose
- Streamlined code for better readability and maintainability

## [0.1.7] - 2025-09-22

- Cleaned up outdated comments and removed large commented-out code sections that are no longer used
- Removed unused GPR model implementation, enhanced parameter visualization, and system status summary sections
- Refactored plotting logic into a separate `plotting.py` module for better modularity and maintainability
- Extracted `plot_importance_from_history`, `plot_parameter_space_coverage`, and `plot_simplified_exploration` functions
- Streamlined main script by removing inline matplotlib code and using plotting module functions
- Fixed syntax errors and ensured script compiles successfully

## [0.1.6] - 2025-09-22

- Added SMOKE_TEST environment variable support for faster script execution during testing
- When SMOKE_TEST=1, reduces trial count from 6 to 1 and skips computationally expensive SHAP analysis and plotting sections
- Maintains full functionality when SMOKE_TEST is not set

## [0.1.5] - 2025-01-10

- Simplified dependency handling by removing try-except blocks for optional imports (AX models, RDKit, SHAP)
- Assumed all dependencies are always available, eliminating conditional availability checks
- Removed RDKIT_AVAILABLE flag and related checks in calculate_molecular_descriptors function
- Streamlined code for production use with guaranteed dependency availability

## [0.1.4] - 2025-08-29

- Moved historical composition rescaling (4.8–5.2 mL -> exactly 5.0 mL) to the data-load phase via `normalize_composition_to_five()` for clarity and separation of concerns
- Removed duplicate SMILES block and redundant imports; ensured BoTorch-only GenerationStrategy remains
- Eliminated in-attach rescaling to avoid double-normalization; now assert exact 5.0 mL at attach time with atol=1e-6
- Ensured `df_suggestions` is always defined (fallback to generated batch when GPR scoring is disabled)
- Aligned time bound visuals to 5.0 h and silenced stray expression displays to satisfy linters

## [0.1.3] - 2025-08-26

- Updated `ax_optimisation.ipynb` to enforce a composition constraint (isatin + edot <= 5.0 mL) by removing `toluene` from Ax parameters and computing it as `5.0 - (isatin + edot)` after generation
- Switched Ax to a BoTorch-only GenerationStrategy (BOTORCH_MODULAR with no Sobol warmup) and batched `get_next_trials`
- Replaced the post-generation volume filtering section with constraint-backed generation and updated the explanatory markdown accordingly

## [0.1.2] - 2025-08-21

- Migrated training datasets from Excel to CSV: added `training_data_round1.csv` and `training_data_round2.csv`
- Updated `ax_optimisation.ipynb` and `baybe.ipynb` to load data via `pandas.read_csv`
- Removed legacy `.xlsx` files from the repository
- Created a local Python virtual environment (`.venv`) and installed `pandas`/`openpyxl` to support one-time conversion
- Added `environment.yml` for reproducible Conda-based setup (python 3.13, core scientific stack, and pip extras for Ax/BoTorch/BayBE)

### Patch
- Fixed a misspelt CSV header: `bis:mono cocnentration ` -> `bis:mono concentration` in both CSV files

## [0.1.1] - 2025-08-21

- Renamed Excel files to `training_data_round1.xlsx` and `training_data_round2.xlsx` and updated references in notebooks
- Updated `ax_optimisation.ipynb` to use a custom GenerationStrategy that skips Sobol and uses `BOTORCH_MODULAR` directly
