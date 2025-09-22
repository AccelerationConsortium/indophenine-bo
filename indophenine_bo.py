import os
import numpy as np
import pandas as pd

from ax.service.ax_client import AxClient
from ax.modelbridge.generation_strategy import GenerationStrategy, GenerationStep
from ax.modelbridge.registry import Models
from ax.service.utils.instantiation import ObjectiveProperties

# SAASBO fully Bayesian imports
from botorch.models.fully_bayesian import SaasFullyBayesianSingleTaskGP
from ax.generators.torch.botorch_modular.surrogate import SurrogateSpec, ModelConfig

from plotting import (
    plot_importance_from_history,
    plot_parameter_space_coverage,
    plot_simplified_exploration,
)

# Smoke-test mode: minimal trials and skip heavy/plotting work
SMOKE_TEST = os.getenv("SMOKE_TEST", "").lower() in ("1", "true", "yes", "y")


def process_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise and clean raw experimental data from CSV/Sheets.

    - Drops unnamed columns
    - Renames canonical columns
    - Converts time seconds->hours when needed
    - Coerces numeric types
    - Adds total_conc (isatin + edot + toluene) when available
    - Drops rows missing key fields
    """
    df = df.copy()

    # Drop any 'Unnamed:' columns that come from CSV/Excel exports
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]

    # Trim whitespace from column names
    df.columns = [c.strip() for c in df.columns]

    # Canonical rename map
    rename_map = {
        "H2SO4": "h2so4",
        "isatin": "isatin",
        "isatin (mL)": "isatin",
        "edot": "edot",
        "edot (mL)": "edot",
        "toluene": "toluene",
        "toluene (mL)": "toluene",
        "time (s)": "time",
        "time(s)": "time",
        "time": "time",
        "bis:mono concentration": "bis:mono_concentration",
        "bis:mono cocnentration": "bis:mono_concentration",  # legacy misspelling
        "STDEV": "bis:mono_std",
        "stdev": "bis:mono_std",
    }
    df = df.rename(columns=rename_map)

    # Convert time to hours if it appears to be in seconds
    if "time" in df.columns and pd.api.types.is_numeric_dtype(df["time"]):
        try:
            if df["time"].dropna().mean() > 10:  # heuristic: seconds typically >> 10
                df["time"] = df["time"] / 3600.0
        except Exception:
            pass

    # Coerce numerics where applicable
    numeric_cols = [
        "h2so4",
        "isatin",
        "edot",
        "toluene",
        "time",
        "bis:mono_concentration",
        "bis:mono_std",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Compute total concentration/volume if components exist
    if all(c in df.columns for c in ["isatin", "edot", "toluene"]):
        df["total_conc"] = df[["isatin", "edot", "toluene"]].sum(axis=1)

    # Drop rows without the core outcome or parameters
    required = [
        c
        for c in [
            "h2so4",
            "isatin",
            "edot",
            "toluene",
            "time",
            "bis:mono_concentration",
        ]
        if c in df.columns
    ]
    if required:
        df = df.dropna(subset=required)

    return df


# Utility: Rescale compositions in [4.8, 5.2] to exactly 5.0 mL at load time
def normalize_composition_to_five(
    df: pd.DataFrame,
    cols=("h2so4", "edot", "isatin", "toluene"),
    lower: float = 4.8,
    upper: float = 5.2,
    target: float = 5.0,
    atol: float = 1e-6,
) -> pd.DataFrame:
    df = df.copy()
    # Ensure all required columns exist
    if not all(c in df.columns for c in cols):
        return df
    totals = df[list(cols)].sum(axis=1)
    # Select rows eligible for rescaling
    mask = (
        totals.between(lower, upper, inclusive="both")
        & (~np.isclose(totals, target, rtol=0.0, atol=atol))
        & (totals > 0)
    )
    # Apply proportional scaling only to masked rows
    scale = target / totals
    for c in cols:
        df.loc[mask, c] = df.loc[mask, c] * scale[mask]
    return df


# Load and preprocess training data from Google Sheets
url = "https://docs.google.com/spreadsheets/d/1oyXuT6doA9RNq24BxydJk47CLnMrdZLH0OHzt3Mx-ew/export?format=csv"
df_all = process_data(pd.read_csv(url))

# Normalize compositions early for clarity: rescale totals in [4.8, 5.2] -> 5.0 mL
df_all = normalize_composition_to_five(df_all)

gs = GenerationStrategy(steps=[GenerationStep(model=Models.SAASBO, num_trials=-1)])
ax_client = AxClient(generation_strategy=gs)

ax_client.create_experiment(
    name="chemical_optimisation_comp_constrained_hidden_toluene",
    parameters=[
        {
            "name": "h2so4",
            "type": "range",
            "bounds": [0.08, 0.18],
            "value_type": "float",
        },
        {"name": "edot", "type": "range", "bounds": [0.0, 2.5], "value_type": "float"},
        {
            "name": "isatin",
            "type": "range",
            "bounds": [0.0, 2.5],
            "value_type": "float",
        },
        # toluene is hidden/derived, not included in search space
        {"name": "time", "type": "range", "bounds": [0.5, 5.0], "value_type": "float"},
    ],
    objectives={"bis:mono_concentration": ObjectiveProperties(minimize=False)},
    # Keep the sum of free params <= 5.0 to ensure non-negative toluene when derived
    parameter_constraints=["h2so4 + edot + isatin <= 5.0"],
)

# Collect and attach historical data using toluene from CSV (no derivation).
# If prior runs summed to within [4.8, 5.2] mL, rescale the four constituents to exactly 5.0 mL.
# Otherwise, enforce exact equality with tight tolerance (1e-6) and let errors bubble up.

TOL = 1e-6
historical_experiments = []

for idx, row in df_all.iterrows():
    # Read raw values (no derivation)
    h2so4_v = float(row["h2so4"])
    edot_v = float(row["edot"])
    isatin_v = float(row["isatin"])
    toluene_v = float(row["toluene"])
    time_v = float(row["time"])

    total = h2so4_v + edot_v + isatin_v + toluene_v

    # Enforce exact composition (within tight tolerance)
    assert np.isclose(
        total, 5.0, rtol=0.0, atol=TOL
    ), f"Row {idx}: composition sum {total:.12f} != 5.0 (|diff|={abs(total-5.0):.12e})"

    # Attach only the modeled parameters (toluene is hidden/derived in suggestions)
    parameterization = {
        "h2so4": h2so4_v,
        "edot": edot_v,
        "isatin": isatin_v,
        "time": time_v,
    }

    # Experimental uncertainty if available
    stderr = (
        float(row["bis:mono_std"])
        if "bis:mono_std" in row.index and not pd.isna(row["bis:mono_std"])
        else None
    )

    # Attach and complete trial; let Ax errors bubble naturally
    _, trial_idx = ax_client.attach_trial(parameterization)
    ax_client.complete_trial(
        trial_index=trial_idx,
        raw_data={
            "bis:mono_concentration": (float(row["bis:mono_concentration"]), stderr)
        },
    )

    historical_experiments.append(
        {
            "h2so4": h2so4_v,
            "edot": edot_v,
            "isatin": isatin_v,
            "toluene": toluene_v,  # loaded and possibly rescaled (not derived)
            "time": time_v,
            "outcome": float(row["bis:mono_concentration"]),
            "uncertainty": stderr,
            "volume": total,  # exactly 5.0 after optional rescale
        }
    )

n_trials = 2 if SMOKE_TEST else 6
batch_trials = []

# Request trials in batches and compute hidden toluene to satisfy exact 5.0 mL total volume
request_size = n_trials
parameterizations, optimization_complete = ax_client.get_next_trials(request_size)
for trial_idx, parameters in list(parameterizations.items()):
    h2so4 = parameters["h2so4"]
    edot = parameters["edot"]
    isatin = parameters["isatin"]
    # Derive toluene so that h2so4 + edot + isatin + toluene = 5.0
    toluene = 5.0 - (h2so4 + edot + isatin)
    # Guard against numerical jitter
    if toluene < 0:
        toluene = 0.0
    batch_trials.append(
        {
            "trial_idx": trial_idx,
            "h2so4": h2so4,
            "edot": edot,
            "isatin": isatin,
            "toluene": toluene,  # hidden/derived
            "time": parameters["time"],
            "volume": 5.0,
            "volume_valid": True,
        }
    )


df_batch = pd.DataFrame(batch_trials)

print(df_batch)

# Ensure suggestions dataframe exists even if GPR scoring is disabled
df_suggestions = df_batch.copy()

# %% [markdown]
# ## 4. SHAP Analysis
#
if not SMOKE_TEST:
    # SHAP importance analysis
    param_names = ["h2so4", "edot", "isatin", "toluene", "time"]
    param_units = ["mL", "mL", "g", "mL", "h"]
    plot_importance_from_history(historical_experiments, param_names, param_units)

    # Parameter space coverage
    plot_parameter_space_coverage(historical_experiments, df_suggestions)

# %% [markdown]
# ## 5. Simplified Exploration Visualisation
#
if len(historical_experiments) > 0 and not SMOKE_TEST:
    plot_simplified_exploration(historical_experiments, df_suggestions)

# %%
print(df_suggestions)
