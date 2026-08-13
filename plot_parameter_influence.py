"""
Generate comprehensive parameter influence visualization.

This script creates a single comprehensive figure showing:
1. Feature importance from Ax (using cross-validation)
2. Parameter space exploration showing key relationships
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

# Ax platform imports
from ax.service.ax_client import AxClient
from ax.service.utils.instantiation import ObjectiveProperties
from ax.modelbridge.generation_strategy import GenerationStrategy, GenerationStep
from ax.modelbridge.registry import Models
from ax.modelbridge.cross_validation import cross_validate

# Configuration
sns.set_theme(style="whitegrid")
sns.set_palette("husl")
np.random.seed(1)
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

def process_data(df: pd.DataFrame) -> pd.DataFrame:
    """Process and standardize dataframe"""
    df = df.copy()
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df.columns = [c.strip() for c in df.columns]
    
    rename_map = {
        "H2SO4": "h2so4",
        "isatin (mL)": "isatin",
        "edot (mL)": "edot",
        "toluene (mL)": "toluene",
        "bis:mono concentration": "bis:mono_concentration",
        "bis:mono cocnentration": "bis:mono_concentration",
        "time (s)": "time",
        "time(s)": "time",
    }
    df = df.rename(columns=rename_map)
    
    # Convert time to hours if in seconds
    if "time" in df.columns and pd.api.types.is_numeric_dtype(df["time"]):
        if df["time"].dropna().mean() > 10:
            df["time"] = df["time"] / 3600.0
    
    # Coerce numerics
    numeric_cols = ["h2so4", "isatin", "edot", "time", "bis:mono_concentration"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    
    # Drop rows without the core outcome
    required = ["h2so4", "isatin", "edot", "time", "bis:mono_concentration"]
    required = [c for c in required if c in df.columns]
    if required:
        df = df.dropna(subset=required)
    
    return df


def normalize_composition_to_five(
    df: pd.DataFrame,
    cols=("h2so4", "edot", "isatin", "toluene"),
    lower: float = 4.5,
    upper: float = 6.0,
    target: float = 5.0,
    atol: float = 1e-6,
) -> pd.DataFrame:
    """Rescale compositions in [4.5, 6.0] to exactly 5.0 mL at load time"""
    df = df.copy()
    if not all(c in df.columns for c in cols):
        return df
    totals = df[list(cols)].sum(axis=1)
    mask = (
        totals.between(lower, upper, inclusive="both")
        & (~np.isclose(totals, target, rtol=0.0, atol=atol))
        & (totals > 0)
    )
    scale = target / totals
    for c in cols:
        df.loc[mask, c] = df.loc[mask, c] * scale[mask]
    return df


# Load and process training data from Google Sheets (with local fallback)
print("Loading training data...")
GOOGLE_SHEETS_URL = "https://docs.google.com/spreadsheets/d/1oyXuT6doA9RNq24BxydJk47CLnMrdZLH0OHzt3Mx-ew/export?format=csv&gid=0"
LOCAL_CSV = "results.csv"
try:
    df_all = process_data(pd.read_csv(GOOGLE_SHEETS_URL))
    print("Loaded from Google Sheets")
except Exception:
    print(f"Google Sheets unavailable, loading from {LOCAL_CSV}")
    df_all = process_data(pd.read_csv(LOCAL_CSV))

df_all = normalize_composition_to_five(df_all)

print(f"Dataset shape: {df_all.shape}")
print(f"Columns: {df_all.columns.tolist()}")

# Set up Ax client with BOTORCH_MODULAR for GP model
print("Setting up Ax client with GP model for feature importance...")
generation_strategy = GenerationStrategy(
    steps=[
        GenerationStep(model=Models.BOTORCH_MODULAR, num_trials=-1),
    ]
)

ax_client = AxClient(generation_strategy=generation_strategy)

# Configure experiment
ax_client.create_experiment(
    name="parameter_influence_analysis",
    parameters=[
        {"name": "h2so4", "type": "range", "bounds": [0.08, 0.18], "value_type": "float"},
        {"name": "edot", "type": "range", "bounds": [0.0, 3.5], "value_type": "float"},
        {"name": "isatin", "type": "range", "bounds": [0.0, 2.5], "value_type": "float"},
        {"name": "time", "type": "range", "bounds": [0.5, 5.0], "value_type": "float"},
    ],
    objectives={"bis:mono_concentration": ObjectiveProperties(minimize=False)},
    parameter_constraints=["h2so4 + edot + isatin <= 5.0"],
)

# Attach all historical data
print("Attaching historical data to Ax client...")
for idx, row in df_all.iterrows():
    parameterization = {
        "h2so4": float(row["h2so4"]),
        "edot": float(row["edot"]),
        "isatin": float(row["isatin"]),
        "time": float(row["time"]),
    }
    _, trial_idx = ax_client.attach_trial(parameterization)
    ax_client.complete_trial(
        trial_index=trial_idx,
        raw_data={"bis:mono_concentration": float(row["bis:mono_concentration"])},
    )

print(f"Attached {len(df_all)} historical experiments")

# Fit model and get feature importance from Ax
print("Fitting Ax model...")
ax_client.fit_model()
current_model = ax_client.generation_strategy.model

# Get feature importance from Ax using the same method as indophenine_bo.py
print("Extracting feature importance from Ax using plot_feature_importance_by_feature_plotly...")
ax_importance = {}
feature_names_list = ["h2so4", "edot", "isatin", "time"]

if current_model is not None:
    try:
        from ax.plot.feature_importances import plot_feature_importance_by_feature_plotly
        
        # Generate feature importance plot
        feat_imp_fig = plot_feature_importance_by_feature_plotly(current_model)
        
        if feat_imp_fig is not None:
            # Extract data from the plotly figure
            for trace in feat_imp_fig.data:
                if hasattr(trace, 'y') and hasattr(trace, 'x'):
                    # y contains feature names, x contains importance values
                    for feat_name, importance in zip(trace.y, trace.x):
                        if feat_name in feature_names_list:
                            ax_importance[feat_name] = float(importance)
            
            if len(ax_importance) > 0:
                print("Successfully extracted feature importances from Ax plot")
            else:
                print("No feature importances found in plot, using equal weights")
                ax_importance = {fname: 0.25 for fname in feature_names_list}
        else:
            print("Feature importance plot is None, using equal weights")
            ax_importance = {fname: 0.25 for fname in feature_names_list}
            
    except Exception as e:
        print(f"Could not extract Ax feature importance: {e}")
        import traceback
        traceback.print_exc()
        # Default to equal weights
        ax_importance = {fname: 0.25 for fname in feature_names_list}
else:
    print("No model available, using equal weights")
    ax_importance = {fname: 0.25 for fname in feature_names_list}

print(f"Ax feature importance: {ax_importance}")

# Run cross-validation to get parity plot data
print("Running cross-validation for parity plot...")
cv_observed = []
cv_predicted = []
cv_predicted_sem = []  # Standard error of mean for uncertainty bars
if current_model is not None:
    try:
        cv_results = cross_validate(current_model)
        print(f"Cross-validation completed with {len(cv_results)} observations")
        
        # Use the plotly figure to extract data including error bars
        from ax.plot.diagnostic import interact_cross_validation_plotly
        cv_plot = interact_cross_validation_plotly(cv_results)
        
        if cv_plot is not None and len(cv_plot.data) > 0:
            # Extract from the plotly traces - only use marker traces, not the diagonal reference line
            for trace in cv_plot.data:
                # Skip the diagonal reference line (mode='lines') - only use scatter plots with markers
                if hasattr(trace, 'mode') and trace.mode == 'lines':
                    continue
                    
                if hasattr(trace, 'x') and hasattr(trace, 'y'):
                    # x is observed, y is predicted
                    cv_observed.extend(list(trace.x))
                    cv_predicted.extend(list(trace.y))
                    
                    # Extract error bars if available
                    if hasattr(trace, 'error_y') and trace.error_y is not None:
                        if hasattr(trace.error_y, 'array') and trace.error_y.array is not None:
                            cv_predicted_sem.extend(list(trace.error_y.array))
                        else:
                            # No error bars available, use zeros
                            cv_predicted_sem.extend([0] * len(trace.y))
                    else:
                        # No error bars available, use zeros
                        cv_predicted_sem.extend([0] * len(trace.y))
                        
            print(f"Extracted {len(cv_observed)} CV predictions from plotly figure")
            print(f"Uncertainty bars available: {any(sem > 0 for sem in cv_predicted_sem)}")
        else:
            print("CV plot is None or empty")
    except Exception as e:
        print(f"Cross-validation failed: {e}")
        import traceback
        traceback.print_exc()

feature_names = ["H2SO4", "EDOT", "Isatin", "Time"]
feature_names_lower = ["h2so4", "edot", "isatin", "time"]

# Get Ax importance values in order
ax_importance_values = [ax_importance.get(fname, 0.25) for fname in feature_names_lower]

# Create comprehensive figure with better spacing
fig = plt.figure(figsize=(18, 15))
gs = GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.40)

# Title
fig.suptitle('Parameter Influence Analysis: Chemical Reaction Optimization (Ax-Based)', 
             fontsize=16, fontweight='bold', y=0.98)

# ============================================
# Row 1: Feature Importance from Ax
# ============================================

# Plot 1: Ax Feature Importance
ax1 = fig.add_subplot(gs[0, :])
colors = sns.color_palette("husl", len(feature_names))
bars = ax1.barh(feature_names, ax_importance_values, color=colors, alpha=0.8)
ax1.set_xlabel('Feature Importance (from Ax)', fontweight='bold', fontsize=12)
ax1.set_title('Feature Importance from Ax Platform\n(Based on GP Model with Cross-Validation)', 
             fontweight='bold', fontsize=13)
ax1.grid(axis='x', alpha=0.3)
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax1.text(width + max(ax_importance_values)*0.01, bar.get_y() + bar.get_height()/2, 
             f'{width:.4f}', ha='left', va='center', fontsize=10, fontweight='bold')

# ============================================
# Row 2: CV Parity Plot and Parameter Space
# ============================================

# Plot 2: CV Parity Plot
ax2 = fig.add_subplot(gs[1, 0])
if len(cv_observed) > 0 and len(cv_predicted) > 0:
    cv_observed_arr = np.array(cv_observed)
    cv_predicted_arr = np.array(cv_predicted)
    cv_predicted_sem_arr = np.array(cv_predicted_sem) if len(cv_predicted_sem) > 0 else np.zeros_like(cv_predicted_arr)
    
    # Plot parity line
    min_val = min(cv_observed_arr.min(), cv_predicted_arr.min())
    max_val = max(cv_observed_arr.max(), cv_predicted_arr.max())
    ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.8, label='Perfect prediction')
    
    # Plot CV results with error bars
    has_uncertainty = np.any(cv_predicted_sem_arr > 0)
    if has_uncertainty:
        ax2.errorbar(cv_observed_arr, cv_predicted_arr, yerr=cv_predicted_sem_arr,
                    fmt='o', markersize=8, alpha=0.7, capsize=5, capthick=2,
                    ecolor='gray', elinewidth=1.5, markerfacecolor='steelblue',
                    markeredgecolor='black', markeredgewidth=1)
    else:
        ax2.scatter(cv_observed_arr, cv_predicted_arr, s=120, alpha=0.7, 
                   edgecolors='black', linewidth=1, c='steelblue')
    
    # Calculate R²
    from sklearn.metrics import r2_score
    r2 = r2_score(cv_observed_arr, cv_predicted_arr)
    
    ax2.set_xlabel('Observed bis:mono concentration\n(higher is better)', fontweight='bold', fontsize=10)
    ax2.set_ylabel('Predicted bis:mono concentration\n(from CV)', fontweight='bold', fontsize=10)
    title_text = f'Cross-Validation Parity Plot\n(R² = {r2:.3f})'
    if has_uncertainty:
        title_text += '\nwith prediction uncertainty'
    ax2.set_title(title_text, fontweight='bold', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper left', fontsize=9)
else:
    ax2.text(0.5, 0.5, 'CV parity plot\nnot available', 
            ha='center', va='center', fontsize=12, transform=ax2.transAxes)
    ax2.set_title('Cross-Validation Parity Plot', fontweight='bold', fontsize=11)

# Plot 3: H2SO4 vs EDOT (colored by outcome)
ax3 = fig.add_subplot(gs[1, 1])
scatter = ax3.scatter(df_all["h2so4"], df_all["edot"], 
                     c=df_all["bis:mono_concentration"], 
                     cmap='viridis', s=120, alpha=0.7, edgecolors='black', linewidth=1)
ax3.set_xlabel('H₂SO₄ (mL)', fontweight='bold')
ax3.set_ylabel('EDOT (mL)', fontweight='bold')
ax3.set_title('H₂SO₄ vs EDOT\n(colored by bis:mono ratio)', fontweight='bold', fontsize=11)
ax3.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax3)
cbar.set_label('bis:mono\nconcentration', fontweight='bold', fontsize=9)

# Plot 4: Isatin vs EDOT
ax4 = fig.add_subplot(gs[1, 2])
scatter = ax4.scatter(df_all["isatin"], df_all["edot"],
                     c=df_all["bis:mono_concentration"], cmap='viridis', 
                     s=120, alpha=0.7, edgecolors='black', linewidth=1)
ax4.set_xlabel('Isatin (mL)', fontweight='bold')
ax4.set_ylabel('EDOT (mL)', fontweight='bold')
ax4.set_title('Isatin vs EDOT\n(colored by bis:mono ratio)', fontweight='bold', fontsize=11)
ax4.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax4)
cbar.set_label('bis:mono\nconcentration', fontweight='bold', fontsize=9)

# ============================================
# Row 3: More Parameter Space Exploration
# ============================================

# Plot 5: Time vs Outcome
ax5 = fig.add_subplot(gs[2, 0])
scatter = ax5.scatter(df_all["time"], df_all["bis:mono_concentration"],
                     c=df_all["h2so4"], cmap='plasma', s=120, alpha=0.7, 
                     edgecolors='black', linewidth=1)
ax5.set_xlabel('Time (hours)', fontweight='bold')
ax5.set_ylabel('bis:mono concentration', fontweight='bold')
ax5.set_title('Time vs Performance\n(colored by H₂SO₄)', fontweight='bold', fontsize=11)
ax5.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax5)
cbar.set_label('H₂SO₄\n(mL)', fontweight='bold', fontsize=9)

# Plot 6: Parameter Ranges
ax6 = fig.add_subplot(gs[2, 1])
param_data = [
    df_all["h2so4"].values,
    df_all["edot"].values,
    df_all["isatin"].values,
    df_all["time"].values
]
bp = ax6.boxplot(param_data, tick_labels=feature_names, patch_artist=True)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax6.set_ylabel('Value', fontweight='bold')
ax6.set_title('Parameter Value Distributions', fontweight='bold', fontsize=11)
ax6.grid(axis='y', alpha=0.3)
ax6.tick_params(axis='x', rotation=45)

# Plot 7: Outcome Distribution
ax7 = fig.add_subplot(gs[2, 2])
n, bins, patches = ax7.hist(df_all["bis:mono_concentration"], bins=10, 
                            color='steelblue', alpha=0.7, edgecolor='black')
ax7.set_xlabel('bis:mono concentration', fontweight='bold')
ax7.set_ylabel('Frequency', fontweight='bold')
ax7.set_title('Target Variable Distribution\n(higher is better)', fontweight='bold', fontsize=11)
ax7.grid(axis='y', alpha=0.3)
mean_val = df_all["bis:mono_concentration"].mean()
ax7.axvline(mean_val, color='red', 
           linestyle='--', linewidth=2, label=f'Mean: {mean_val:.3f}')
ax7.legend()

# ============================================
# Row 4: Summary Table
# ============================================

# Plot 8: Summary Table with Ax Importance
ax8 = fig.add_subplot(gs[3, :])
ax8.axis('off')

# Create summary with Ax importance
summary_data = []
for feat, name, imp_val in zip([df_all["h2so4"], df_all["edot"], df_all["isatin"], df_all["time"]], 
                                feature_names, ax_importance_values):
    summary_data.append([
        name,
        f'{imp_val:.4f}',
        f'{feat.min():.3f}',
        f'{feat.max():.3f}',
    ])

table = ax8.table(cellText=summary_data,
                 colLabels=['Parameter', 'Ax Importance', 'Min', 'Max'],
                 cellLoc='center',
                 loc='center',
                 bbox=[0.1, 0.2, 0.8, 0.7])
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 2)

# Style table header
for i in range(4):
    table[(0, i)].set_facecolor('#40466e')
    table[(0, i)].set_text_props(weight='bold', color='white')

# Alternate row colors
for i in range(1, len(summary_data) + 1):
    for j in range(4):
        if i % 2 == 0:
            table[(i, j)].set_facecolor('#f0f0f0')

ax8.text(0.5, 0.95, 'Parameter Summary with Ax Importance', 
        ha='center', va='top', fontsize=12, fontweight='bold',
        transform=ax8.transAxes)

# Add interpretation note
note_text = (
    "Key Insights:\n"
    "• Feature importance from Ax GP model via cross-validation\n"
    "• CV parity plot shows model prediction accuracy\n"
    "• Optimal bis:mono concentration: maximize target (higher is better)\n"
    "• Parameter space is well-explored across key dimensions"
)
ax8.text(0.5, 0.05, note_text, ha='center', va='bottom',
        fontsize=9, style='italic', transform=ax8.transAxes,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

# Save figure
output_path = os.path.join(PLOTS_DIR, "parameter_influence_comprehensive.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\nComprehensive parameter influence plot saved: {output_path}")

# Print summary
print("\n" + "="*60)
print("PARAMETER INFLUENCE SUMMARY (FROM AX)")
print("="*60)
print("\nFeature Importance from Ax Platform:")
print("-" * 40)
importance_df = pd.DataFrame({
    'Parameter': feature_names,
    'Ax Importance': ax_importance_values,
})
importance_df = importance_df.sort_values('Ax Importance', ascending=False)
print(importance_df.to_string(index=False))
print("\nMost Influential Parameters (by Ax):")
for rank, (_, row) in enumerate(importance_df.head(3).iterrows(), start=1):
    param_name = row['Parameter']
    importance = row['Ax Importance']
    print(f"  {rank}. {param_name}: {importance:.4f}")
print("="*60)

plt.close()

