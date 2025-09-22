# %% [markdown]
# # Chemical Reaction Optimisation using Ax
#
# Bayesian optimisation of bis:mono ratio using Ax platform with SHAP analysis.

# %% [markdown]
# ## 1. Setup Dependencies
#
# Import required libraries and configure settings.

# %%
# Essential imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Ax platform
from ax.service.ax_client import AxClient
from ax.service.utils.instantiation import ObjectiveProperties

try:
    from ax.modelbridge.factory import Models
    from ax.modelbridge.generation_strategy import GenerationStep, GenerationStrategy
    from ax.models.torch.botorch_modular.surrogate import SurrogateSpec, ModelConfig
    from botorch.models import SaasFullyBayesianSingleTaskGP

    AX_MODELS_AVAILABLE = True
except ImportError:
    AX_MODELS_AVAILABLE = False

# SHAP analysis
import shap

# Molecular descriptors
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors

    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

# Set plotting style
sns.set_theme(style="whitegrid")
sns.set_palette("husl")

# Set random seed for reproducibility
np.random.seed(1)

# Environment variables
import os
SMOKE_TEST = os.getenv("SMOKE_TEST", "").lower() in ["1", "true", "yes"]

# SMILES strings for chemical components
SMILES_DATA = {
    "isatin": "O=C1C2=CC=CC=C2C(=O)N(CC(C)CCC)1",
    "edot": "c1cc2OCCOc2s1",
    "h2so4": "OS(=O)(=O)O",
    "toluene": "Cc1ccccc1",
}

# %% [markdown]
# ## 2. Load and Process Data
#
# Load training data and prepare for Ax optimisation.

# %% [markdown]
# ## Configuration
#
# Set cross-validation method and molecular descriptor options.

# %%
# Configuration Settings
# =====================

# Cross-validation method selection
# Options: 'LOO' (Leave-One-Out) or 'KF' (K-Fold)
CV_METHOD = "LOO"  # Change to 'KF' for K-Fold cross-validation
K_FOLDS = 5  # Number of folds for K-Fold CV (only used when CV_METHOD = 'KF')

# (SMILES_DATA already defined above)

# %%
# Data cleaning and standardisation utilities
import pandas as pd


def calculate_molecular_descriptors(smiles_dict):
    """Calculate molecular descriptors from SMILES strings"""
    descriptors = {}

    if not RDKIT_AVAILABLE:
        return descriptors

    # Only calculate basic descriptors to avoid overfitting with small dataset
    for name, smiles in smiles_dict.items():
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                descriptors[f"{name}_mw"] = Descriptors.MolWt(mol)
                descriptors[f"{name}_logp"] = Descriptors.MolLogP(mol)
        except Exception:
            pass

    return descriptors


def process_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise raw CSV data into the columns expected by the notebook.
    - Drop unnamed helper columns
    - Rename columns to canonical names
    - Convert time to hours (if provided in seconds)
    - Coerce numeric dtypes and compute total_conc
    - Add molecular descriptors
    Returns a cleaned DataFrame with columns like:
      ['h2so4','isatin','edot','toluene','time','bis:mono_concentration','bis:mono_std','total_conc']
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
        "edot": "edot",
        "toluene": "toluene",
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


# %%
# Load and preprocess training data from CSV
df_train = process_data(pd.read_csv("training_data_round1.csv"))
df_retrain = process_data(pd.read_csv("training_data_round2.csv"))

# Normalize compositions early for clarity: rescale totals in [4.8, 5.2] -> 5.0 mL
df_train = normalize_composition_to_five(df_train)
df_retrain = normalize_composition_to_five(df_retrain)

# %% [markdown]
# ## Enhanced Optimisation with Uncertainty Data
#
# The optimisation now incorporates experimental uncertainty (standard deviation) from the Excel data. This provides several key benefits:
#
# 1. **Improved Bayesian Model**: Ax uses uncertainty to better weight experimental observations
# 2. **Better Acquisition Function**: Uncertainty helps balance exploration vs exploitation
# 3. **Realistic Confidence**: Model predictions account for experimental noise
# 4. **RMSE Validation**: More robust cross-validation using Root Mean Square Error instead of R²
#
# The standard deviation data represents measurement uncertainty from independent replicate experiments.

# %%
# Build combined dataframe for downstream use
try:
    df_all = pd.concat([df_train, df_retrain], ignore_index=True)
except NameError:
    # If earlier cells haven't run yet, build from raw CSVs
    df_all = process_data(pd.read_csv("training_data_round1.csv"))
    try:
        df_all = pd.concat(
            [df_all, process_data(pd.read_csv("training_data_round2.csv"))],
            ignore_index=True,
        )
    except Exception:
        pass

# %%
print(df_all)

# %% [markdown]
# ## 3. Define Search Space
#
# Configure parameter ranges and constraints for Ax.

# %%
# Set up the optimisation experiment with SAASBO configuration
# Use Models.BOTORCH_MODULAR with SaasFullyBayesianSingleTaskGP surrogate specification

# Create SAASBO surrogate specification
surrogate_spec = SurrogateSpec(
    model_configs=[
        ModelConfig(
            botorch_model_class=SaasFullyBayesianSingleTaskGP,
            mll_options={"num_samples": 256, "warmup_steps": 512, "thinning": 16},
        )
    ],
)

gs = GenerationStrategy(
    steps=[GenerationStep(
        model=Models.BOTORCH_MODULAR, 
        num_trials=-1,
        model_kwargs={
            "surrogate_spec": surrogate_spec,
        }
    )]
)
ax_client = AxClient(generation_strategy=gs)

# Configure experiment: hide toluene and enforce composition via derived variable
# Free parameters: h2so4, edot, isatin, time
# Composition rule: h2so4 + edot + isatin + toluene = 5.0 mL, where toluene = 5.0 - (h2so4 + edot + isatin)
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

import numpy as np  # ensure available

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

# %%
# Composition-constrained trial generation (batched)

n_trials = 1 if SMOKE_TEST else 6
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
# ## Composition Constraint Note
#
# We enforce an exact 5.0 mL total using a hidden/derived solvent (toluene):
#
# - The Ax search space only includes H₂SO₄, EDOT, Isatin, and Time.
# - A linear constraint keeps h2so4 + edot + isatin ≤ 5.0 so the derived toluene is non-negative.
# - After generation, we set toluene = 5.0 − (h2so4 + edot + isatin) and record volume = 5.0 for every suggestion.

# %% [markdown]
# ## 4. SHAP Analysis
#
# Calculate and visualise parameter importance using SHAP values.

# %%
# Enhanced parameter importance analysis with improved visualisation
try:
    trials_df = ax_client.experiment.fetch_data().df

    if len(trials_df) < 3:
        # Use historical data for analysis instead
        param_names = ["h2so4", "edot", "isatin", "time"]
        param_units = ["mL", "mL", "mL", "hours"]  # Proper units for display
        param_labels = [
            f"{name.upper()} ({unit})" for name, unit in zip(param_names, param_units)
        ]

        # Analyse historical experiments for parameter importance
        X_hist = []
        y_hist = []
        for exp in historical_experiments:
            X_hist.append([exp[param] for param in param_names])
            y_hist.append(exp["outcome"])

        if len(X_hist) >= 3:
            X_hist = np.array(X_hist)
            y_hist = np.array(y_hist)

            # Calculate correlations for parameter importance
            correlations = []
            for i, param in enumerate(param_names):
                corr = abs(np.corrcoef(X_hist[:, i], y_hist)[0, 1])
                correlations.append(corr)

            # Enhanced colour scheme for better visualisation
            colours = [
                "#2E8B57",
                "#4169E1",
                "#DC143C",
                "#FF8C00",
                "#9932CC",
            ]  # Distinct colours for each parameter
            edge_colours = [
                "#1F5F3F",
                "#2F4F8F",
                "#8B0000",
                "#FF4500",
                "#6A1B9A",
            ]  # Darker edges

            # Create enhanced importance plot
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

            # Enhanced parameter importance bar chart
            bars = ax1.bar(
                param_labels,
                correlations,
                color=colours,
                alpha=0.8,
                edgecolor=edge_colours,
                linewidth=2,
            )

            ax1.set_ylabel(
                "Absolute Correlation with bis:mono Ratio", fontweight="bold"
            )
            ax1.set_title(
                "Parameter Importance Analysis\n(Historical Data)",
                fontweight="bold",
                pad=20,
            )
            ax1.grid(True, alpha=0.3, linestyle="--")
            ax1.set_ylim(0, max(correlations) * 1.1)

            # Rotate x-labels for better readability
            plt.setp(ax1.get_xticklabels(), rotation=45, ha="right")

            # Add correlation values on bars with better formatting
            for bar, corr, colour in zip(bars, correlations, colours):
                height = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.005,
                    f"{corr:.3f}",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                    fontsize=11,
                    color="black",
                )

                # Add importance ranking on bars
                importance_rank = sorted(
                    enumerate(correlations), key=lambda x: x[1], reverse=True
                )
                for rank, (idx, _) in enumerate(importance_rank):
                    if bar == bars[idx]:
                        ax1.text(
                            bar.get_x() + bar.get_width() / 2.0,
                            height / 2,
                            f"#{rank+1}",
                            ha="center",
                            va="center",
                            fontweight="bold",
                            fontsize=12,
                            color="white",
                            bbox=dict(boxstyle="circle", facecolor="black", alpha=0.7),
                        )

            # Enhanced scatter plot for most important parameter
            most_important_idx = np.argmax(correlations)
            most_important_param = param_names[most_important_idx]
            most_important_label = param_labels[most_important_idx]

            # Create gradient colour map for outcome values
            scatter = ax2.scatter(
                X_hist[:, most_important_idx],
                y_hist,
                c=y_hist,
                cmap="viridis",
                s=100,
                alpha=0.8,
                edgecolors="black",
                linewidth=1.5,
            )

            ax2.set_xlabel(most_important_label, fontweight="bold")
            ax2.set_ylabel("bis:mono Ratio", fontweight="bold")
            ax2.set_title(
                f"Key Parameter Relationship\n{most_important_label}",
                fontweight="bold",
                pad=20,
            )
            ax2.grid(True, alpha=0.3, linestyle="--")

            # Add colour bar for outcome values
            cbar = plt.colorbar(scatter, ax=ax2)
            cbar.set_label("bis:mono Ratio", fontweight="bold")

            # Add trend line for key parameter (optional, if scipy available)
            try:
                from scipy import stats  # type: ignore
            except Exception:
                stats = None  # type: ignore

            if stats is not None:  # type: ignore
                slope, intercept, r_value, p_value, std_err = stats.linregress(
                    X_hist[:, most_important_idx], y_hist
                )
                line_x = np.linspace(
                    X_hist[:, most_important_idx].min(),
                    X_hist[:, most_important_idx].max(),
                    100,
                )
                line_y = slope * line_x + intercept
                ax2.plot(
                    line_x,
                    line_y,
                    "r--",
                    alpha=0.8,
                    linewidth=2,
                    label=f"Trend (R² = {r_value**2:.3f})",
                )
                ax2.legend()

            plt.tight_layout()
            plt.show()

except Exception:
    pass


# %% [markdown]
# ## 5. Generate and Display Suggested Experiments
#
# Generate a DataFrame of suggested experiments based on the current Ax model, ensuring total volume does not exceed 5 mL, and show predicted output values.

# %%
# # Enhanced suggestion generation with improved GPR model and robust cross-validation
# import warnings
# from sklearn.gaussian_process import GaussianProcessRegressor
# from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
# from sklearn.model_selection import cross_val_score, LeaveOneOut, KFold
# from sklearn.preprocessing import StandardScaler
# from sklearn.metrics import mean_squared_error

# warnings.filterwarnings('ignore')

# def perform_robust_cross_validation(model, X, y, cv_method='LOO', k_folds=5):
#     """
#     Perform robust cross-validation with multiple methods
#     """
#     if cv_method == 'LOO':
#         cv = LeaveOneOut()
#         cv_name = "Leave-One-Out"
#     elif cv_method == 'KF':
#         cv = KFold(n_splits=k_folds, shuffle=True, random_state=1)
#         cv_name = f"{k_folds}-Fold"
#     else:
#         raise ValueError("cv_method must be 'LOO' or 'KF'")

#     # Perform cross-validation using RMSE (negative MSE square rooted)
#     cv_scores = cross_val_score(model, X, y, cv=cv, scoring='neg_mean_squared_error')
#     cv_rmse_scores = np.sqrt(-cv_scores)

#     return cv_rmse_scores, cv_name

# # Prepare training data from historical experiments (chemical parameters only, hidden toluene derived for display only)
# X_train = []
# y_train = []
# param_names = ['h2so4', 'edot', 'isatin', 'time']

# for exp in historical_experiments:
#     features = [exp[param] for param in param_names]
#     X_train.append(features)
#     y_train.append(exp['outcome'])

# X_train = np.array(X_train)
# y_train = np.array(y_train)

# if len(X_train) > 3:
#     # Build GPR model with stronger regularisation for small dataset
#     scaler = StandardScaler()
#     X_train_scaled = scaler.fit_transform(X_train)

#     # More conservative kernel with stronger regularisation
#     n_features = X_train_scaled.shape[1]
#     kernel = (ConstantKernel(1.0, (0.1, 10.0)) *
#               Matern(length_scale=[1.0]*n_features, length_scale_bounds=(0.5, 5.0), nu=2.5) +
#               WhiteKernel(noise_level=0.05, noise_level_bounds=(0.01, 0.5)))

#     gpr_model = GaussianProcessRegressor(
#         kernel=kernel,
#         alpha=0.05,  # Increased alpha for better regularisation
#         n_restarts_optimizer=15,
#         random_state=1,
#         normalize_y=True
#     )

#     gpr_model.fit(X_train_scaled, y_train)

#     # Robust cross-validation with both methods
#     cv_scores_primary, cv_name_primary = perform_robust_cross_validation(
#         gpr_model, X_train_scaled, y_train, CV_METHOD, K_FOLDS)
#     cv_rmse_mean = cv_scores_primary.mean()
#     cv_rmse_std = cv_scores_primary.std()

#     # Secondary CV method for comparison
#     secondary_method = 'KF' if CV_METHOD == 'LOO' else 'LOO'
#     try:
#         cv_scores_secondary, cv_name_secondary = perform_robust_cross_validation(
#             gpr_model, X_train_scaled, y_train, secondary_method, K_FOLDS)
#         cv_rmse_secondary = cv_scores_secondary.mean()
#         cv_rmse_std_secondary = cv_scores_secondary.std()
#     except Exception:
#         pass

#     # Model reliability assessment
#     data_range = y_train.max() - y_train.min()
#     relative_rmse = cv_rmse_mean / data_range
#     reliability = "High" if relative_rmse < 0.05 else "Moderate" if relative_rmse < 0.15 else "Low"

#     # Get predictions for generated trials
#     trial_predictions = []

#     # Use the new composition-constrained batch_trials
#     if 'batch_trials' in locals() and len(batch_trials) > 0:
#         for trial_data in batch_trials:
#             param_values = [trial_data[param] for param in param_names]

#             param_scaled = scaler.transform([param_values])
#             pred_mean, pred_std = gpr_model.predict(param_scaled, return_std=True)

#             trial_predictions.append({
#                 'trial': trial_data['trial_idx'],
#                 'h2so4': trial_data['h2so4'],
#                 'edot': trial_data['edot'],
#                 'isatin': trial_data['isatin'],
#                 'toluene': trial_data['toluene'],  # derived for display
#                 'time': trial_data['time'],
#                 'volume': trial_data['volume'],
#                 'predicted': pred_mean[0],
#                 'uncertainty': pred_std[0]
#             })

#     else:
#         # Fallback to existing approach for trials in ax_client
#         for trial_idx, trial in ax_client.experiment.trials.items():
#             if trial.status.name == 'RUNNING':
#                 params = trial.arm.parameters
#                 param_values = [params[param] for param in param_names]

#                 param_scaled = scaler.transform([param_values])
#                 pred_mean, pred_std = gpr_model.predict(param_scaled, return_std=True)
#                 # Derive toluene for display
#                 derived_toluene = 5.0 - (params['h2so4'] + params['edot'] + params['isatin'])
#                 volume = 5.0

#                 trial_predictions.append({
#                     'trial': trial_idx,
#                     'h2so4': params['h2so4'],
#                     'edot': params['edot'],
#                     'isatin': params['isatin'],
#                     'toluene': derived_toluene,
#                     'time': params['time'],
#                     'volume': volume,
#                     'predicted': pred_mean[0],
#                     'uncertainty': pred_std[0]
#                 })

#     # Create suggestions DataFrame
#     if trial_predictions:
#         df_suggestions = pd.DataFrame(trial_predictions)

#         # All suggestions now have exact 5.0 mL volume by construction
#         df_valid = df_suggestions.copy()

#         if len(df_valid) > 0:
#             # Sort by predicted value
#             df_valid = df_valid.sort_values('predicted', ascending=False)
#             df_suggestions = df_valid

# else:
#     df_suggestions = pd.DataFrame()  # Empty DataFrame for compatibility

# %%
print(df_suggestions)

# %%
df_suggestions.to_csv("suggestions_3.csv", index=False)

# %%
# Parameter Space Coverage Analysis with fixed 5.0 mL total (toluene derived)

# Get historical data
ehist = []
for exp in historical_experiments:
    ehist.append(
        [exp["h2so4"], exp["edot"], exp["isatin"], exp["toluene"], exp["time"]]
    )
ehist = np.array(ehist)

# Get all new suggestions
new_data = []
for _, row in df_suggestions.iterrows():
    new_data.append(
        [row["h2so4"], row["edot"], row["isatin"], row["toluene"], row["time"]]
    )
new_data = np.array(new_data) if len(new_data) > 0 else np.array([]).reshape(0, 5)

# Create visualisation
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

# Plot 1: EDOT vs Isatin
ax1.scatter(
    ehist[:, 1],
    ehist[:, 2],
    c="blue",
    alpha=0.7,
    s=60,
    label="Historical data",
    edgecolors="darkblue",
    linewidth=1,
)

if len(new_data) > 0:
    ax1.scatter(
        new_data[:, 1],
        new_data[:, 2],
        c="green",
        alpha=0.8,
        s=80,
        marker="s",
        label="New (Derived toluene; volume 5.0)",
        edgecolors="darkgreen",
        linewidth=1.5,
    )

ax1.set_xlabel("EDOT (mL)")
ax1.set_ylabel("Isatin (g)")
ax1.set_title("EDOT vs Isatin")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Toluene vs Time (toluene derived)
ax2.scatter(
    ehist[:, 3],
    ehist[:, 4],
    c="blue",
    alpha=0.7,
    s=60,
    label="Historical data",
    edgecolors="darkblue",
    linewidth=1,
)

if len(new_data) > 0:
    ax2.scatter(
        new_data[:, 3],
        new_data[:, 4],
        c="green",
        alpha=0.8,
        s=80,
        marker="s",
        label="New (Derived toluene; volume 5.0)",
        edgecolors="darkgreen",
        linewidth=1.5,
    )

ax2.set_xlabel("Toluene (mL)")
ax2.set_ylabel("Time (h)")
ax2.set_title("Toluene (derived) vs Time")
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3: Volume distribution (fixed at 5.0)
volumes_hist = [5.0 for _ in historical_experiments]
volumes_new = df_suggestions["volume"].values if len(df_suggestions) > 0 else []

ax3.hist(
    volumes_hist,
    bins=[4.95, 5.0, 5.05],
    alpha=0.7,
    label="Historical",
    color="blue",
    edgecolor="darkblue",
)
if len(volumes_new) > 0:
    ax3.hist(
        volumes_new,
        bins=[4.95, 5.0, 5.05],
        alpha=0.7,
        label="New suggestions",
        color="red",
        edgecolor="darkred",
    )

ax3.set_xlabel("Total Volume (mL)")
ax3.set_ylabel("Frequency")
ax3.set_title("Volume Distribution (Fixed 5.0 mL)")
ax3.legend()
ax3.grid(True, alpha=0.3)

# Plot 4: Parameter ranges comparison
param_names = ["H₂SO₄", "EDOT", "Isatin", "Toluene", "Time"]
param_bounds_list = [[0.08, 0.18], [0.0, 2.5], [0.0, 2.5], [0.0, 2.0], [0.5, 5.0]]

hist_ranges = []
new_ranges = []

for i in range(5):
    hist_min, hist_max = np.min(ehist[:, i]), np.max(ehist[:, i])
    hist_ranges.append(hist_max - hist_min)

    if len(new_data) > 0:
        new_min, new_max = np.min(new_data[:, i]), np.max(new_data[:, i])
        new_ranges.append(new_max - new_min)
    else:
        new_ranges.append(0)

x = np.arange(len(param_names))
width = 0.35

ax4.bar(
    x - width / 2, hist_ranges, width, label="Historical range", color="blue", alpha=0.7
)
ax4.bar(
    x + width / 2,
    new_ranges,
    width,
    label="New suggestions range",
    color="red",
    alpha=0.7,
)

ax4.set_xlabel("Parameters")
ax4.set_ylabel("Range covered")
ax4.set_title("Parameter Space Exploration")
ax4.set_xticks(x)
ax4.set_xticklabels(param_names)
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %%
# # Enhanced parameter visualisation and cross-validation

# def create_enhanced_parameter_plot():
#     """Create enhanced single-panel parameter space visualisation"""
#     if len(df_suggestions) == 0:
#         return

#     # Get most important parameters for axes
#     param_names = ['h2so4', 'edot', 'isatin', 'time']

#     # Find the outcome column
#     outcome_col = None
#     for col in df_train.columns:
#         if any(keyword in col.lower() for keyword in ['bis', 'mono', 'outcome', 'target', 'yield']):
#             outcome_col = col
#             break

#     if outcome_col is None:
#         return

#     # Use correlation analysis for parameter importance
#     correlations = []
#     for param in param_names:
#         if param in df_train.columns:
#             corr = abs(df_train[param].corr(df_train[outcome_col]))
#             correlations.append((param, corr))

#     # Sort by importance and select top 2
#     correlations.sort(key=lambda x: x[1], reverse=True)
#     most_important = correlations[0][0].upper()
#     second_important = correlations[1][0].upper()

#     # Create enhanced visualisation
#     fig, ax = plt.subplots(1, 1, figsize=(12, 8))

#     # Historical data
#     hist_x = df_train[correlations[0][0]].values
#     hist_y = df_train[correlations[1][0]].values
#     hist_outcomes = df_train[outcome_col].values

#     # Suggested experiments data
#     suggestions_x = df_suggestions[correlations[0][0]].values
#     suggestions_y = df_suggestions[correlations[1][0]].values

#     # Create color map for historical data based on outcomes
#     scatter1 = ax.scatter(hist_x, hist_y, c=hist_outcomes, cmap='viridis',
#                          s=100, alpha=0.7, edgecolors='black', linewidth=1,
#                          label='Historical Data')

#     # Plot suggested experiments with consistent colouring
#     scatter2 = ax.scatter(suggestions_x, suggestions_y, c='red',
#                          s=120, alpha=0.8, marker='^', edgecolors='darkred',
#                          linewidth=1.5, label='New Suggestions')

#     # Add colorbar for historical outcomes
#     cbar = plt.colorbar(scatter1, ax=ax)
#     cbar.set_label(f'{outcome_col}', fontsize=12, fontweight='bold')

#     # Enhance plot formatting
#     ax.set_xlabel(f'{most_important}', fontsize=14, fontweight='bold')
#     ax.set_ylabel(f'{second_important}', fontsize=14, fontweight='bold')
#     ax.set_title('Enhanced Parameter Space Exploration\nHistorical vs. Suggested Experiments',
#                 fontsize=16, fontweight='bold', pad=20)

#     # Add grid and legend
#     ax.grid(True, alpha=0.3)
#     ax.legend(fontsize=12, loc='best')

#     # Add statistical information
#     best_historical = hist_outcomes.max()
#     best_hist_idx = hist_outcomes.argmax()

#     # Annotate best historical point
#     ax.annotate(f'Best Historical\n({best_historical:.3f})',
#                 xy=(hist_x[best_hist_idx], hist_y[best_hist_idx]),
#                 xytext=(10, 10), textcoords='offset points',
#                 bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
#                 arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))

#     # Add summary statistics box
#     stats_text = f"""Exploration Summary:
#     Historical: {len(hist_outcomes)} experiments
#     Suggested: {len(suggestions_x)} new trials
#     Best outcome: {best_historical:.3f}
#     Parameter range ({most_important}): {hist_x.min():.3f} - {hist_x.max():.3f}
#     Parameter range ({second_important}): {hist_y.min():.3f} - {hist_y.max():.3f}"""

#     ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
#             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

#     plt.tight_layout()
#     plt.show()

# # Enhanced Cross-Validation using RMSE
# def enhanced_cross_validation():
#     """Perform enhanced cross-validation analysis using RMSE"""
#     if 'gpr_model' not in globals() or gpr_model is None:
#         return 0, 0

#     # Use the existing trained model and scaled data
#     X_scaled = scaler.transform(X_train)

#     # Leave-One-Out Cross-Validation
#     loo = LeaveOneOut()
#     loo_rmse_scores = []

#     for train_idx, test_idx in loo.split(X_scaled):
#         X_loo_train, X_loo_test = X_scaled[train_idx], X_scaled[test_idx]
#         y_loo_train, y_loo_test = y_train[train_idx], y_train[test_idx]

#         # Create temporary model with same kernel
#         temp_model = GaussianProcessRegressor(
#             kernel=gpr_model.kernel_,
#             alpha=1e-6,
#             random_state=1,
#             normalize_y=True
#         )
#         temp_model.fit(X_loo_train, y_loo_train)
#         loo_pred = temp_model.predict(X_loo_test)

#         # Calculate RMSE for this fold
#         rmse = np.sqrt(mean_squared_error(y_loo_test, loo_pred))
#         loo_rmse_scores.append(rmse)

#     loo_rmse_mean = np.mean(loo_rmse_scores)
#     loo_rmse_std = np.std(loo_rmse_scores)

#     # K-Fold Cross-Validation for comparison
#     kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=1)
#     kf_rmse_scores = []

#     for train_idx, test_idx in kf.split(X_scaled):
#         X_kf_train, X_kf_test = X_scaled[train_idx], X_scaled[test_idx]
#         y_kf_train, y_kf_test = y_train[train_idx], y_train[test_idx]

#         temp_model = GaussianProcessRegressor(
#             kernel=gpr_model.kernel_,
#             alpha=1e-6,
#             random_state=1,
#             normalize_y=True
#         )
#         temp_model.fit(X_kf_train, y_kf_train)
#         kf_pred = temp_model.predict(X_kf_test)

#         # Calculate RMSE for this fold
#         rmse = np.sqrt(mean_squared_error(y_kf_test, kf_pred))
#         kf_rmse_scores.append(rmse)

#     kf_rmse_mean = np.mean(kf_rmse_scores)
#     kf_rmse_std = np.std(kf_rmse_scores)

#     # Model reliability assessment
#     data_range = y_train.max() - y_train.min()
#     primary_method = CV_METHOD
#     primary_rmse = loo_rmse_mean if primary_method == 'LOO' else kf_rmse_mean

#     relative_rmse = primary_rmse / data_range
#     reliability = "High" if relative_rmse < 0.05 else "Moderate" if relative_rmse < 0.15 else "Low"

#     return primary_rmse, relative_rmse

# # Execute enhanced validation and visualisation
# if len(df_train) >= 5:  # Minimum data for meaningful analysis
#     cv_rmse, relative_rmse = enhanced_cross_validation()
#     create_enhanced_parameter_plot()


# %%
# # Enhanced Model Performance Assessment with RMSE
# best_historical = max(exp['outcome'] for exp in historical_experiments) if historical_experiments else 0.0

# if 'predicted' in df_suggestions.columns and len(df_suggestions) > 0:
#     best_predicted = df_suggestions['predicted'].max()
#     performance_gap = ((best_historical - best_predicted) / best_historical) * 100 if best_historical > 0 else 0

# # Model reliability assessment using RMSE
# if 'gpr_model' in globals() and gpr_model is not None:
#     data_range = y_train.max() - y_train.min() if 'y_train' in globals() else 1.0

#     # Use the cross-validation RMSE from the enhanced CV function
#     if 'cv_rmse_mean' in locals():
#         relative_rmse = cv_rmse_mean / data_range
#         reliability = "High" if relative_rmse < 0.05 else "Moderate" if relative_rmse < 0.15 else "Low"

# # High-potential experiments with enhanced analysis
# if 'predicted' in df_suggestions.columns and len(df_suggestions) > 0:
#     top_experiments = df_suggestions.nlargest(3, 'predicted')

# %%
# # System Status Summary with Enhanced Features
# # Core metrics and validation completed
# data_experiments = len(historical_experiments)
# training_samples = len(X_train) if 'X_train' in locals() else 0

# # SMILES integration status
# rdkit_status = RDKIT_AVAILABLE
# mol_descriptors_available = len(mol_descriptors) if 'mol_descriptors' in locals() else 0

# # Model performance metrics
# if 'gpr_model' in globals() and gpr_model is not None:
#     model_trained = True
#     cv_method = CV_METHOD
# else:
#     model_trained = False

# # Suggestions generated
# suggestions_count = len(df_suggestions) if 'df_suggestions' in locals() else 0
# uncertainty_available = 'uncertainty' in df_suggestions.columns if suggestions_count > 0 else False

# # Best conditions found
# if len(historical_experiments) > 0:
#     best_exp = max(historical_experiments, key=lambda x: x['outcome'])
#     best_outcome = best_exp['outcome']
#     optimal_conditions = {param: best_exp[param] for param in ['h2so4', 'edot', 'isatin', 'time']}

# # Validation status
# validation_implemented = 'cv_rmse_mean' in locals() if model_trained else False


# %%
# Parameter Space Coverage Analysis (no 4.8–5.2 bands; fixed 5.0 mL)
# ===============================

# (Removed unused matplotlib.patches imports)
import numpy as np


def create_simplified_exploration_plot():
    """Create a clean, focused visualisation of parameter space exploration"""

    # Get historical data
    hist_data = []
    outcomes = []
    for exp in historical_experiments:
        hist_data.append(
            [exp["h2so4"], exp["edot"], exp["isatin"], exp["toluene"], exp["time"]]
        )
        outcomes.append(exp["outcome"])

    hist_data = np.array(hist_data)
    outcomes = np.array(outcomes)

    # Get new suggestions (all have exact 5.0 mL volume by construction)
    if len(df_suggestions) > 0:
        valid_suggestions = df_suggestions.copy()
        new_data = []
        for _, row in valid_suggestions.iterrows():
            new_data.append(
                [row["h2so4"], row["edot"], row["isatin"], row["toluene"], row["time"]]
            )
        new_data = (
            np.array(new_data) if len(new_data) > 0 else np.array([]).reshape(0, 5)
        )
    else:
        new_data = np.array([]).reshape(0, 5)

    # Create focused 2x2 plot layout
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Parameter Space Exploration: Key Relationships", fontsize=16, fontweight="bold"
    )

    # Plot 1: H2SO4 vs EDOT
    ax1 = axes[0, 0]
    if len(hist_data) > 0:
        scatter1 = ax1.scatter(
            hist_data[:, 0],
            hist_data[:, 1],
            c=outcomes,
            cmap="viridis",
            s=100,
            alpha=0.8,
            edgecolors="black",
            linewidth=1,
            label="Historical",
        )
        plt.colorbar(scatter1, ax=ax1, label="bis:mono ratio")

    if len(new_data) > 0:
        ax1.scatter(
            new_data[:, 0],
            new_data[:, 1],
            c="red",
            s=150,
            marker="^",
            alpha=0.9,
            edgecolors="darkred",
            linewidth=2,
            label="New suggestions",
        )

    ax1.set_xlabel("Sulphuric acid (mL)", fontweight="bold")
    ax1.set_ylabel("EDOT (mL)", fontweight="bold")
    ax1.set_title("Acid vs EDOT Volume", fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Time exploration
    ax2 = axes[0, 1]
    if len(hist_data) > 0:
        ax2.scatter(
            hist_data[:, 4],
            outcomes,
            c="steelblue",
            s=100,
            alpha=0.8,
            edgecolors="darkblue",
            linewidth=1,
            label="Historical",
        )

    if len(new_data) > 0:
        new_predictions = (
            valid_suggestions["predicted"].values
            if "predicted" in valid_suggestions.columns
            else [1.0] * len(new_data)
        )
        ax2.scatter(
            new_data[:, 4],
            new_predictions,
            c="red",
            s=150,
            marker="^",
            alpha=0.9,
            edgecolors="darkred",
            linewidth=2,
            label="New suggestions",
        )

    ax2.set_xlabel("Time (hours)", fontweight="bold")
    ax2.set_ylabel("bis:mono ratio", fontweight="bold")
    ax2.set_title("Time vs Performance", fontweight="bold")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Parameter range coverage (simplified bar chart)
    ax3 = axes[1, 0]
    param_names = ["H₂SO₄", "EDOT", "Isatin", "Toluene", "Time"]
    param_bounds = [(0.08, 0.18), (0.0, 2.5), (0.0, 2.5), (0.0, 2.0), (0.5, 5.0)]

    historical_coverage = []
    new_coverage = []

    for i, (param, bounds) in enumerate(zip(param_names, param_bounds)):
        if len(hist_data) > 0:
            hist_range = hist_data[:, i].max() - hist_data[:, i].min()
            total_range = bounds[1] - bounds[0]
            hist_cov = (hist_range / total_range) * 100
            historical_coverage.append(hist_cov)

            if len(new_data) > 0:
                combined = np.concatenate([hist_data[:, i], new_data[:, i]])
                new_range = combined.max() - combined.min()
                new_cov = (new_range / total_range) * 100
                new_coverage.append(new_cov - hist_cov)  # Expansion
            else:
                new_coverage.append(0)
        else:
            historical_coverage.append(0)
            new_coverage.append(0)

    x_pos = np.arange(len(param_names))
    bars1 = ax3.bar(
        x_pos,
        historical_coverage,
        color="steelblue",
        alpha=0.8,
        label="Historical coverage",
    )
    bars2 = ax3.bar(
        x_pos,
        new_coverage,
        bottom=historical_coverage,
        color="coral",
        alpha=0.8,
        label="New exploration",
    )

    ax3.set_xlabel("Parameters", fontweight="bold")
    ax3.set_ylabel("Coverage (%)", fontweight="bold")
    ax3.set_title("Parameter Space Coverage", fontweight="bold")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(param_names)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis="y")

    # Add percentage labels on bars
    for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
        total_height = bar1.get_height() + bar2.get_height()
        if total_height > 5:  # Only label significant bars
            ax3.text(
                bar1.get_x() + bar1.get_width() / 2.0,
                total_height + 1,
                f"{total_height:.0f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

    # Plot 4: Fixed volume check (no bands)
    ax4 = axes[1, 1]

    if len(df_suggestions) > 0:
        volumes = df_suggestions["volume"].values
        predictions = (
            df_suggestions["predicted"].values
            if "predicted" in df_suggestions.columns
            else [1.0] * len(volumes)
        )

        scatter4 = ax4.scatter(
            volumes,
            predictions,
            c="green",
            s=120,
            alpha=0.8,
            edgecolors="black",
            linewidth=1.5,
            label="New suggestions",
        )

        ax4.set_xlabel("Total Volume (mL)", fontweight="bold")
        ax4.set_ylabel("Predicted bis:mono ratio", fontweight="bold")
        ax4.set_title("Fixed Volume (5.0 mL)", fontweight="bold")
        ax4.legend()
        ax4.grid(True, alpha=0.3)
    else:
        ax4.text(
            0.5,
            0.5,
            "No suggestions available",
            ha="center",
            va="center",
            transform=ax4.transAxes,
            fontsize=14,
            fontweight="bold",
        )
        ax4.set_title("Fixed Volume (5.0 mL)", fontweight="bold")

    plt.tight_layout()
    plt.show()


# Execute the visualisation
if len(historical_experiments) > 0:
    create_simplified_exploration_plot()

# %%
# # Comparative yield plot: Historical vs Predicted with uncertainty
# if len(historical_experiments) > 0 and len(df_suggestions) > 0:
#     fig, ax = plt.subplots(figsize=(12, 8))

#     # Historical data with uncertainty
#     hist_outcomes = [exp['outcome'] for exp in historical_experiments]
#     hist_uncertainties = [exp['uncertainty'] for exp in historical_experiments]
#     hist_indices = range(len(hist_outcomes))

#     # Predicted data with uncertainty
#     pred_outcomes = df_suggestions['predicted'].values
#     pred_uncertainties = df_suggestions['uncertainty'].values
#     pred_indices = range(len(hist_outcomes), len(hist_outcomes) + len(pred_outcomes))

#     # Plot historical data
#     ax.errorbar(hist_indices, hist_outcomes, yerr=hist_uncertainties,
#                 fmt='o', color='steelblue', markersize=8, capsize=5,
#                 label='Historical Experiments', alpha=0.8, linewidth=2)

#     # Plot predicted data
#     ax.errorbar(pred_indices, pred_outcomes, yerr=pred_uncertainties,
#                 fmt='^', color='red', markersize=10, capsize=5,
#                 label='Predicted Experiments', alpha=0.8, linewidth=2)

#     ax.set_xlabel('Experiment Index', fontweight='bold', fontsize=12)
#     ax.set_ylabel('bis:mono Ratio', fontweight='bold', fontsize=12)
#     ax.set_title('Experimental vs Predicted Yields with Uncertainty', fontweight='bold', fontsize=14)
#     ax.legend(fontsize=12)
#     ax.grid(True, alpha=0.3)

#     plt.tight_layout()
#     plt.show()

# %%
print(df_suggestions)
