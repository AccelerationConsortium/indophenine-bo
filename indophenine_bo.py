"""
Chemical Reaction Optimisation using Ax

Bayesian optimisation of bis:mono ratio using Ax platform.
"""

# Standard library imports
import os
from datetime import datetime

# Third-party imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap  # SHAP analysis for feature explanations

# Ax platform imports
from ax.service.ax_client import AxClient
from ax.service.utils.instantiation import ObjectiveProperties
from ax.modelbridge.cross_validation import cross_validate
from ax.plot.diagnostic import interact_cross_validation_plotly
from ax.plot.feature_importances import (
    plot_feature_importance_by_feature_plotly,
)
from ax.modelbridge.generation_strategy import GenerationStrategy, GenerationStep
from ax.modelbridge.registry import Models

# Molecular descriptors
try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

# Configuration
sns.set_theme(style="whitegrid")
sns.set_palette("husl")
np.random.seed(1)

# Cross-validation method selection
CV_METHOD = "LOO"  # Options: 'LOO' (Leave-One-Out) or 'KF' (K-Fold)
K_FOLDS = 5  # Number of folds for K-Fold CV (only used when CV_METHOD = 'KF')

# SMILES strings for chemical components
SMILES_DATA = {
    "isatin": "O=C1C2=CC=CC=C2C(=O)N(CC(C)CCC)1",
    "edot": "c1cc2OCCOc2s1",
    "h2so4": "OS(=O)(=O)O",
    "toluene": "Cc1ccccc1",
}

# Create plots directory if it doesn't exist
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


def save_plot(filename_prefix, plt_obj=None):
    """Save plot with static filename."""
    filename = f"{filename_prefix}.png"
    
    filepath = os.path.join(PLOTS_DIR, filename)
    
    if plt_obj is None:
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
    else:
        plt_obj.savefig(filepath, dpi=300, bbox_inches='tight')
    
    print(f"Plot saved: {filepath}")
    return filepath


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
    Standardise raw CSV data into the columns expected by the analysis.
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


def normalize_composition_to_five(
    df: pd.DataFrame,
    cols=("h2so4", "edot", "isatin", "toluene"),
    lower: float = 4.8,
    upper: float = 5.2,
    target: float = 5.0,
    atol: float = 1e-6,
) -> pd.DataFrame:
    """Rescale compositions in [4.8, 5.2] to exactly 5.0 mL at load time"""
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





# Load and preprocess training data from CSV
print("Loading training data...")
df_train = process_data(pd.read_csv("training_data_round1.csv"))
df_retrain = process_data(pd.read_csv("training_data_round2.csv"))

# Normalize compositions early for clarity: rescale totals in [4.8, 5.2] -> 5.0 mL
df_train = normalize_composition_to_five(df_train)
df_retrain = normalize_composition_to_five(df_retrain)

# Build combined dataframe for downstream use
df_all = pd.concat([df_train, df_retrain], ignore_index=True)
print(f"Combined dataset shape: {df_all.shape}")
print(df_all.head())

# Set up Ax client with custom generation strategy to use GP model
print("Setting up Ax optimisation client...")

# Create a custom generation strategy using SAASBO (try simpler approach first)
try:
    # Try SAASBO with high-dimensional search
    generation_strategy = GenerationStrategy(
        steps=[
            GenerationStep(
                model=Models.SOBOL,
                num_trials=5,  # Initial Sobol trials for exploration
            ),
            GenerationStep(
                model=Models.SAASBO,
                num_trials=-1,  # Use SAASBO indefinitely after initialization
            )
        ]
    )
    print("Using SAASBO generation strategy")
except Exception as e:
    print(f"SAASBO not available, falling back to BoTorch Modular: {e}")
    # Fallback to the original configuration
    generation_strategy = GenerationStrategy(
        steps=[
            GenerationStep(
                model=Models.BOTORCH_MODULAR,
                num_trials=-1,  # Use indefinitely
            )
        ]
    )

ax_client = AxClient(generation_strategy=generation_strategy)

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

# Attach historical experimental data to Ax client
print("Attaching historical experimental data...")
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

print(f"Attached {len(historical_experiments)} historical experiments")

# Generate new trial suggestions using Ax
print("Generating new trial suggestions...")
n_trials = 6
batch_trials = []

# Request trials in batches and compute hidden toluene to satisfy exact 5.0 mL total volume
parameterizations, optimization_complete = ax_client.get_next_trials(n_trials)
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

df_suggestions = pd.DataFrame(batch_trials)
print(f"Generated {len(df_suggestions)} new suggestions")
print(df_suggestions)

# Cross-validation and feature importance analysis
print("Performing cross-validation analysis...")
try:
    # Force model fitting after attaching historical data
    print("Fitting model for cross-validation...")
    ax_client.fit_model()
    
    # Get the current model from the generation strategy
    current_model = ax_client.generation_strategy.model
    if current_model is not None:
        print("Running cross-validation...")
        cv_results = cross_validate(current_model)
        
        # Create cross-validation plot
        cv_plot = interact_cross_validation_plotly(cv_results)
        if cv_plot is not None:
            # Update y-axis label to indicate that higher values are better
            cv_plot.update_layout(
                yaxis_title="Predicted bis:mono concentration (higher is better)",
                xaxis_title="Observed bis:mono concentration (higher is better)"
            )
            cv_plot.write_image(os.path.join(PLOTS_DIR, "cross_validation.png"))
            cv_plot.write_html(os.path.join(PLOTS_DIR, "cross_validation.html"))
            print(f"Cross-validation plot saved: {os.path.join(PLOTS_DIR, 'cross_validation.png')}")
            print(f"Cross-validation HTML saved: {os.path.join(PLOTS_DIR, 'cross_validation.html')}")
        
        print("Generating feature importance plots...")
        try:
            # Feature importance by feature
            feat_imp_by_feature = plot_feature_importance_by_feature_plotly(current_model)
            if feat_imp_by_feature is not None:
                feat_imp_by_feature.write_image(os.path.join(PLOTS_DIR, "feature_importance_by_feature.png"))
                feat_imp_by_feature.write_html(os.path.join(PLOTS_DIR, "feature_importance_by_feature.html"))
                print(f"Feature importance by feature plot saved: {os.path.join(PLOTS_DIR, 'feature_importance_by_feature.png')}")
                print(f"Feature importance by feature HTML saved: {os.path.join(PLOTS_DIR, 'feature_importance_by_feature.html')}")
        except Exception as e:
            print(f"Feature importance by feature plot failed: {e}")
            
        # SHAP analysis for feature explanations
        print("Generating SHAP analysis...")
        try:
            # Extract training data for SHAP analysis
            X_train = []
            y_train = []
            for exp in historical_experiments:
                X_train.append([exp["h2so4"], exp["edot"], exp["isatin"], exp["time"]])
                y_train.append(exp["outcome"])
            
            if len(X_train) > 0:
                X_train = np.array(X_train)
                y_train = np.array(y_train)
                
                # Create a simplified sklearn model for SHAP (since Ax models are complex)
                from sklearn.ensemble import RandomForestRegressor
                rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
                rf_model.fit(X_train, y_train)
                
                # SHAP analysis
                explainer = shap.TreeExplainer(rf_model)
                shap_values = explainer.shap_values(X_train)
                
                # SHAP summary plot
                plt.figure(figsize=(10, 6))
                shap.summary_plot(
                    shap_values, 
                    X_train, 
                    feature_names=["h2so4", "edot", "isatin", "time"],
                    show=False
                )
                plt.title("SHAP Feature Importance (higher is better for bis:mono concentration)")
                save_plot("shap_summary")
                plt.close()
                
                print(f"SHAP summary plot saved: {os.path.join(PLOTS_DIR, 'shap_summary.png')}")
                
        except Exception as e:
            print(f"SHAP analysis failed: {e}")
            import traceback
            traceback.print_exc()
            
    else:
        print("No model available for cross-validation (may be in initialization phase)")
        
except Exception as e:
    print(f"Cross-validation analysis failed: {e}")
    import traceback
    traceback.print_exc()

# Create visualizations
print("Creating parameter space exploration plot...")
if len(historical_experiments) > 0:
    # Create a clean, focused visualisation of parameter space exploration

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
    param_names = ["H₂SO₄", "EDOT", "Isatin", "Time"]
    param_bounds_list = [[0.08, 0.18], [0.0, 2.5], [0.0, 2.5], [0.5, 5.0]]

    historical_coverage = []
    new_coverage = []

    for i, (param, bounds) in enumerate(zip(param_names, param_bounds_list)):
        total_range = bounds[1] - bounds[0]
        if len(hist_data) > 0:
            hist_range = hist_data[:, i].max() - hist_data[:, i].min()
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
    ax3.grid(True, alpha=0.3)

    # Plot 4: Volume consistency check
    ax4 = axes[1, 1]
    volumes_hist = [5.0 for _ in historical_experiments]
    volumes_new = df_suggestions["volume"].values if len(df_suggestions) > 0 else []

    ax4.hist(
        volumes_hist,
        bins=[4.95, 5.0, 5.05],
        alpha=0.7,
        label="Historical",
        color="blue",
        edgecolor="darkblue",
    )
    if len(volumes_new) > 0:
        ax4.hist(
            volumes_new,
            bins=[4.95, 5.0, 5.05],
            alpha=0.7,
            label="New suggestions",
            color="red",
            edgecolor="darkred",
        )

    ax4.set_xlabel("Total Volume (mL)")
    ax4.set_ylabel("Frequency")
    ax4.set_title("Volume Distribution (Fixed 5.0 mL)")
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    # Save the plot
    save_plot("parameter_space_exploration")
    plt.show()

print("Analysis complete! Check the plots directory for saved visualizations.")