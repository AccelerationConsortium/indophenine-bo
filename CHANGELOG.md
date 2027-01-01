# Changelog

All notable changes to this project will be documented in this file.

## [0.2.0] - 2026-12-31

- Merged the analysis code and data of PR #7.
- Added `paper/`: Supplementary Information source, the script that generates its tables, figures and numbers, and the held-out predictions it uses.
- Merged the experimental sections and figures of the coauthors' Word SI (14 December 2026) into `paper/si.tex`.
- Added `campaign_2025-08/`: the BayBE notebook of August 2025 (commit `722dbbe`).
- Added `campaign_2025-09/`: the script and output that produced the final batch of suggestions (commit `a47b618`), which was only on the branch of the closed PR #8.
- Added `paper/si_part2.pdf` and the script that builds it: the prompts to AI tools, their posted outputs and the project discussion, from all issue and pull request threads, and a local Claude Code session with private details removed.
- Added `CITATION.cff`, `.zenodo.json` and `.gitattributes` for a Zenodo release.

## [0.1.7] - 2026-12-23

- Added `loco_cv_original/`: the original Ax and scikit-learn scripts behind the held-out R² values posted in issue #13.

## [0.1.6] - 2026-12-24

- Added `loco_cv_rf_vs_saasbo.ipynb`: leave-one-condition-out cross-validation of the random forest behind the SHAP figure and the SAASBO GP, on an embedded copy of `results.csv` (PR #7, commit `b98474f`). Runs in Colab. Executed with botorch 0.19.0, scikit-learn 1.10.0 (issue #13).

## [0.1.5] - 2026-12-22

- Added `CLAUDE.md` with project context and analysis conventions.
- Added `.github/workflows/claude.yml` so `@claude` mentions in issues and PRs start a Claude Code session.

## [0.1.9] - 2026-06-24

- Added CSV export of the SHAP analysis points so collaborators can re-plot the
  beeswarm summary:
  - `plots/shap_values.csv`
  - columns: `experiment_number`, `<feature>_value`, `<feature>_shap` (for
    `h2so4`, `edot`, `isatin`, `time`), `bis_mono_ratio`, `base_value`

## [0.1.8] - 2026-06-15

- Added Excel export for the "Experiment Number vs Concentration Ratio" panel data:
  - `plots/experiment_number_vs_concentration_ratio.xlsx`
  - columns: `experiment_number`, `bis_mono_ratio`

## [0.1.7] - 2026-06-08

- **Parameter space exploration plot**: Reworked to focus on space coverage of completed experiments rather than BO suggestions
  - Removed the "new suggestions" overlays from the scatter panels
  - Removed the volume-distribution subplot
  - Added percentage labels to the parameter space coverage bar chart
  - Replaced the volume subplot with an experiment-number vs. bis:mono concentration ratio scatter plot

## [0.1.6] - 2025-01-12

- **Code structure changes**: Unwrapped all function definitions per reviewer feedback
- **Removed function-based architecture**: Converted `setup_ax_client()`, `attach_historical_data()`, `generate_suggestions()`, `create_simplified_exploration_plot()`, and `main()` functions back to inline execution
- **Removed main guard**: Eliminated `if __name__ == "__main__":` construct as requested
- **Simplified execution flow**: Code now runs directly when imported, following more script-like execution pattern
- **Maintained functionality**: All Ax client setup, data attachment, suggestions generation, and plotting code preserved but now inline
- **Plot saving**: Preserved `save_plot()` utility function for automatic plot saving using a static filename (no timestamps)
- **Data management**: Migrated data source to Google Sheets with local `results.csv` fallback; removed obsolete per-round CSV files
- **SAASBO optimisation**: Switched from SEBO to SAASBO (Sparse Axis-Aligned Subspace Bayesian Optimization) via `Models.SAASBO`
- **Removed unused imports**: Cleaned up unused `datetime`, `plotly.graph_objects`, `make_subplots` imports
- **Added kaleido**: Added kaleido to `environment.yml` for plotly PNG export support

## [0.1.5] - 2025-01-12

- Refactored `indophenine_bo.py` from notebook-style to proper Python module structure:
  - Removed all notebook cell markers (`# %%` and `# %% [markdown]`)
  - Consolidated all imports at the top of the file
  - Converted inline code execution to proper function-based structure
  - Added `main()` function as entry point
  - Implemented automatic plot saving with timestamps in `plots/` directory
  - Improved code organisation and readability
- Enhanced plot functionality:
  - All plots are now automatically saved to disk with timestamps
  - Created `save_plot()` utility function for consistent plot saving
  - Plots are saved with high DPI (300) and proper formatting
- Improved documentation:
  - Updated function docstrings to be more descriptive
  - Removed development comments that belonged in changelog
  - Added proper module-level documentation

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
