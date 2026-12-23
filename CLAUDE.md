@.github/copilot-instructions.md

# Project

Bayesian optimization of the indophenine reaction (isatin + EDOT, H2SO4, toluene). The objective is to maximize the Bis-Indo:Mono-Indo ratio (`bis:mono concentration`). Parameters: H2SO4, isatin and EDOT volumes (mL) and time. Toluene is not a free parameter; it fills the remainder to 5 mL.

## Where things are

- `main` lags behind. Until PR #7 is merged, the current analysis is on its branch, `copilot/fix-f86fa925-62d7-4ffa-a0eb-44a367084783` (`results.csv`, `indophenine_bo.py`, `plots/`). PR #12 (`create_plots`) holds the GP cross-validation notebook.
- Lab data comes from a Google Sheet; `results.csv` is the snapshot. Do not edit measured values. Flag suspected errors to the experimentalists.
- Requires `ax-platform<1` (`environment.yml`).

## Analysis conventions

- `results.csv` has 54 reactions but 23 distinct conditions. Fit on individual replicates and let the model infer noise.
- Cross-validate by leaving out whole conditions, never single rows. Replicates otherwise leak between train and test.
- Always name the model behind an importance figure. `plots/shap_*.png` explain a random forest, not the SAASBO GP used for optimization, and the two rank parameters differently.
- SAASBO importances vary between seeds; report a range over several seeds.

## Manuscript

- Every number in the paper or a reviewer response should trace to a commit, script or data row. Say so when it does not.
- Never commit secrets, and do not print their values in logs or comments.
