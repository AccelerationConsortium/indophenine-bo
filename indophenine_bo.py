import os
import numpy as np
import pandas as pd

from ax.api.client import Client
from ax.api.configs import RangeParameterConfig
from ax.adapter.registry import Generators
from ax.generation_strategy.generation_node import GenerationNode
from ax.generation_strategy.generation_strategy import GenerationStrategy
from ax.generation_strategy.generator_spec import GeneratorSpec

# SAASBO fully Bayesian imports
from ax.generators.torch.botorch_modular.surrogate import SurrogateSpec
from ax.generators.torch.botorch_modular.utils import ModelConfig
from botorch.models.fully_bayesian import SaasFullyBayesianSingleTaskGP

from plotting import (
    plot_importance_from_history,
    plot_parameter_space_coverage,
    plot_simplified_exploration,
)

# Set seeds for reproducibility
import random
import torch
import webbrowser

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

# Smoke-test mode: minimal trials and skip heavy/plotting work
SMOKE_TEST = os.getenv("SMOKE_TEST", "").lower() in ("1", "true", "yes", "y")

# Create plots directory for all visualizations
os.makedirs("plots", exist_ok=True)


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

surrogate_spec = SurrogateSpec(
    model_configs=[
        ModelConfig(
            botorch_model_class=SaasFullyBayesianSingleTaskGP,
            mll_options={"num_samples": 256, "warmup_steps": 512},
        )
    ]
)

gs = GenerationStrategy(
    name="SAASBO-only",
    nodes=[
        GenerationNode(
            node_name="SAASBO",
            generator_specs=[
                GeneratorSpec(
                    generator_enum=Generators.BOTORCH_MODULAR,
                    model_kwargs={"surrogate_spec": surrogate_spec},
                )
            ],
        )
    ],
)
client = Client()

client.configure_experiment(
    parameters=[
        RangeParameterConfig(
            name="h2so4",
            bounds=(0.08, 0.18),
            parameter_type="float",
        ),
        RangeParameterConfig(
            name="edot",
            bounds=(0.5, 2.5),
            parameter_type="float",
        ),
        RangeParameterConfig(
            name="isatin",
            bounds=(0.5, 2.5),
            parameter_type="float",
        ),
        # toluene is hidden/derived, not included in search space
        RangeParameterConfig(
            name="time",
            bounds=(0.5, 5.0),
            parameter_type="float",
        ),
    ],
    parameter_constraints=["h2so4 + edot + isatin <= 5.0"],
    name="chemical_optimisation_comp_constrained_hidden_toluene",
)

client.configure_optimization(objective="bis:mono_concentration")
client.set_generation_strategy(generation_strategy=gs)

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

    # Attach and complete trial; let Ax errors bubble naturally
    trial_idx = client.attach_trial(parameters=parameterization)
    client.complete_trial(
        trial_index=trial_idx,
        raw_data={
            "bis:mono_concentration": (
                float(row["bis:mono_concentration"]),
                0.0,
            )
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
            "volume": total,  # exactly 5.0 after optional rescale
        }
    )

n_trials = 2 if SMOKE_TEST else 6
batch_trials = []

# Request trials in batches and compute hidden toluene to satisfy exact 5.0 mL total volume
request_size = n_trials
parameterizations = client.get_next_trials(max_trials=request_size)
for trial_idx, parameters in parameterizations.items():
    h2so4 = float(parameters["h2so4"])
    edot = float(parameters["edot"])
    isatin = float(parameters["isatin"])
    time = float(parameters["time"])

    # Derive toluene so that h2so4 + edot + isatin + toluene = 5.0
    toluene = 5.0 - (h2so4 + edot + isatin)
    if toluene < -1e-6:
        raise ValueError(
            "Suggested combination exceeds total volume of 5.0 mL:"
            f" h2so4={h2so4:.6f}, edot={edot:.6f}, isatin={isatin:.6f}"
        )
    toluene = float(max(toluene, 0.0))
    volume = h2so4 + edot + isatin + toluene
    volume_valid = bool(np.isclose(volume, 5.0, atol=1e-6))

    batch_trials.append(
        {
            "trial_idx": trial_idx,
            "h2so4": h2so4,
            "edot": edot,
            "isatin": isatin,
            "toluene": toluene,  # hidden/derived
            "time": time,
            "volume": volume,
            "volume_valid": volume_valid,
        }
    )

df_batch = pd.DataFrame(batch_trials)

points_for_prediction = [
    {
        "h2so4": row["h2so4"],
        "edot": row["edot"],
        "isatin": row["isatin"],
        "time": row["time"],
    }
    for _, row in df_batch.iterrows()
]

predictions = client.predict(points_for_prediction)
means = [pred["bis:mono_concentration"][0] for pred in predictions]
standard_errors = [pred["bis:mono_concentration"][1] for pred in predictions]

df_batch = df_batch.assign(
    predicted_bis_mono_concentration=means,
    predicted_bis_mono_sem=np.array(standard_errors, dtype=float),
)

print(df_batch)

# Save suggestions to CSV
df_batch.to_csv("suggestions.csv", index=False)
print("Saved suggestions to suggestions.csv")

# Best-so-far trace
import matplotlib.pyplot as plt

objectives = ["bis:mono_concentration"]
# Get trials data from the experiment
trials_data = []
for trial_index, trial in client._experiment.trials.items():
    if trial.status.name == "COMPLETED":
        # Get the objective value from the trial data
        data = trial.fetch_data()
        if data and "bis:mono_concentration" in data.df.columns:
            obj_value = data.df["bis:mono_concentration"].iloc[0]
            trials_data.append((trial_index, obj_value))

# Sort by trial index and create DataFrame
trials_data.sort(key=lambda x: x[0])
df = pd.DataFrame(trials_data, columns=["trial_index", "bis:mono_concentration"])
df = df.set_index("trial_index")

fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
ax.scatter(df.index, df[objectives], ec="k", fc="none", label="Observed")
ax.plot(
    df.index,
    np.minimum.accumulate(df[objectives]),
    color="#0033FF",
    lw=2,
    label="Best to Trial",
)
ax.set_xlabel("Trial Number")
ax.set_ylabel(objectives[0])
ax.legend()
plt.savefig("plots/best_so_far_trace.png")
plt.close()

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
# ## 6. Simplified Exploration Visualisation
#
if len(historical_experiments) > 0 and not SMOKE_TEST:
    plot_simplified_exploration(historical_experiments, df_suggestions)

# %% [markdown]
# ## 7. Ax Built-in Analyses and Visualizations
#
if not SMOKE_TEST:
    # Compute and display Ax analyses
    try:
        cards = client.compute_analyses(display=False)
        print("Ax analyses computed successfully")
        print(f"Generated {len(cards)} analysis cards")

        # Save Plotly cards to PNG and HTML files, and open HTMLs in browser
        for i, card in enumerate(cards):
            try:
                # Flatten the card hierarchy to get individual cards
                flat_cards = card.flatten()
                for j, flat_card in enumerate(flat_cards):
                    if hasattr(flat_card, "get_figure"):  # PlotlyAnalysisCard
                        fig = flat_card.get_figure()
                        png_filename = os.path.join(
                            "plots", f"ax_analysis_{i}_{j}_{flat_card.name}.png"
                        )
                        html_filename = os.path.join(
                            "plots", f"ax_analysis_{i}_{j}_{flat_card.name}.html"
                        )
                        fig.write_image(png_filename)
                        fig.write_html(html_filename)
                        print(
                            f"Saved Plotly card to {png_filename} and {html_filename}"
                        )
                        # Open HTML in browser
                        webbrowser.open(html_filename)
            except Exception as e:
                print(f"Could not save card {i}: {e}")
    except Exception as e:
        print(f"Could not compute Ax analyses: {e}")

# %%
print(df_suggestions)
