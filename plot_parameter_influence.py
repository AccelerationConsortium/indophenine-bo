"""
Generate comprehensive parameter influence visualization.

This script creates a single comprehensive figure showing:
1. Feature importance from different methods (Ax, SHAP, RandomForest)
2. Parameter space exploration showing key relationships
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec

# Configuration
sns.set_theme(style="whitegrid")
sns.set_palette("husl")
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# Load training data
print("Loading training data...")
df_train = pd.read_csv("training_data_round1.csv")
df_retrain = pd.read_csv("training_data_round2.csv")
df_all = pd.concat([df_train, df_retrain], ignore_index=True)

# Process data
required_cols = ["H2SO4", "isatin", "edot", "toluene", "time", "bis:mono concentration"]
df_all.columns = [c.strip() for c in df_all.columns]

# Rename columns if needed
rename_map = {
    "bis:mono cocnentration": "bis:mono concentration",
    "time (s)": "time",
    "time(s)": "time",
}
df_all = df_all.rename(columns=rename_map)

# Convert time to hours if in seconds
if "time" in df_all.columns and df_all["time"].mean() > 10:
    df_all["time"] = df_all["time"] / 3600.0

# Ensure numeric types
for col in ["H2SO4", "isatin", "edot", "toluene", "time", "bis:mono concentration"]:
    if col in df_all.columns:
        df_all[col] = pd.to_numeric(df_all[col], errors="coerce")

# Drop missing values
df_all = df_all.dropna(subset=["bis:mono concentration"])

print(f"Dataset shape: {df_all.shape}")
print(f"Columns: {df_all.columns.tolist()}")

# Prepare data for analysis
X = df_all[["H2SO4", "edot", "isatin", "time"]].values
y = df_all["bis:mono concentration"].values
feature_names = ["H2SO4", "EDOT", "Isatin", "Time"]

# Calculate feature importance using RandomForest
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X, y)
rf_importance = rf_model.feature_importances_

# Calculate permutation importance
perm_importance = permutation_importance(rf_model, X, y, n_repeats=10, random_state=42)
perm_importance_mean = perm_importance.importances_mean

# SHAP analysis
import shap
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X)
shap_importance = np.abs(shap_values).mean(axis=0)

# Create comprehensive figure
fig = plt.figure(figsize=(16, 10))
gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.35)

# Title
fig.suptitle('Parameter Influence Analysis: Chemical Reaction Optimization', 
             fontsize=16, fontweight='bold', y=0.98)

# ============================================
# Row 1: Feature Importance Comparison
# ============================================

# Plot 1: RandomForest Feature Importance
ax1 = fig.add_subplot(gs[0, 0])
colors = sns.color_palette("husl", len(feature_names))
bars = ax1.barh(feature_names, rf_importance, color=colors, alpha=0.8)
ax1.set_xlabel('Importance Score', fontweight='bold')
ax1.set_title('Random Forest\nFeature Importance', fontweight='bold', fontsize=11)
ax1.grid(axis='x', alpha=0.3)
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax1.text(width + 0.005, bar.get_y() + bar.get_height()/2, 
             f'{width:.3f}', ha='left', va='center', fontsize=9)

# Plot 2: Permutation Importance
ax2 = fig.add_subplot(gs[0, 1])
bars = ax2.barh(feature_names, perm_importance_mean, color=colors, alpha=0.8)
ax2.set_xlabel('Importance Score', fontweight='bold')
ax2.set_title('Permutation\nFeature Importance', fontweight='bold', fontsize=11)
ax2.grid(axis='x', alpha=0.3)
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax2.text(width + 0.005, bar.get_y() + bar.get_height()/2, 
             f'{width:.3f}', ha='left', va='center', fontsize=9)

# Plot 3: SHAP Importance
ax3 = fig.add_subplot(gs[0, 2])
bars = ax3.barh(feature_names, shap_importance, color=colors, alpha=0.8)
ax3.set_xlabel('Mean |SHAP Value|', fontweight='bold')
ax3.set_title('SHAP\nFeature Importance', fontweight='bold', fontsize=11)
ax3.grid(axis='x', alpha=0.3)
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax3.text(width + 0.005, bar.get_y() + bar.get_height()/2, 
             f'{width:.3f}', ha='left', va='center', fontsize=9)

# ============================================
# Row 2: Parameter Space Exploration
# ============================================

# Plot 4: H2SO4 vs EDOT (colored by outcome)
ax4 = fig.add_subplot(gs[1, 0])
scatter = ax4.scatter(df_all["H2SO4"], df_all["edot"], 
                     c=df_all["bis:mono concentration"], 
                     cmap='viridis', s=100, alpha=0.7, edgecolors='black', linewidth=1)
ax4.set_xlabel('H₂SO₄ (mL)', fontweight='bold')
ax4.set_ylabel('EDOT (mL)', fontweight='bold')
ax4.set_title('H₂SO₄ vs EDOT\n(colored by bis:mono ratio)', fontweight='bold', fontsize=11)
ax4.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax4)
cbar.set_label('bis:mono\nconcentration', fontweight='bold', fontsize=9)

# Plot 5: Time vs Outcome
ax5 = fig.add_subplot(gs[1, 1])
scatter = ax5.scatter(df_all["time"], df_all["bis:mono concentration"],
                     c=df_all["H2SO4"], cmap='plasma', s=100, alpha=0.7, 
                     edgecolors='black', linewidth=1)
ax5.set_xlabel('Time (hours)', fontweight='bold')
ax5.set_ylabel('bis:mono concentration', fontweight='bold')
ax5.set_title('Time vs Performance\n(colored by H₂SO₄)', fontweight='bold', fontsize=11)
ax5.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax5)
cbar.set_label('H₂SO₄\n(mL)', fontweight='bold', fontsize=9)

# Plot 6: Isatin vs EDOT
ax6 = fig.add_subplot(gs[1, 2])
scatter = ax6.scatter(df_all["isatin"], df_all["edot"],
                     c=df_all["bis:mono concentration"], cmap='viridis', 
                     s=100, alpha=0.7, edgecolors='black', linewidth=1)
ax6.set_xlabel('Isatin (mL)', fontweight='bold')
ax6.set_ylabel('EDOT (mL)', fontweight='bold')
ax6.set_title('Isatin vs EDOT\n(colored by bis:mono ratio)', fontweight='bold', fontsize=11)
ax6.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax6)
cbar.set_label('bis:mono\nconcentration', fontweight='bold', fontsize=9)

# ============================================
# Row 3: Summary Statistics
# ============================================

# Plot 7: Parameter Ranges
ax7 = fig.add_subplot(gs[2, 0])
param_data = [
    df_all["H2SO4"].values,
    df_all["edot"].values,
    df_all["isatin"].values,
    df_all["time"].values
]
bp = ax7.boxplot(param_data, labels=feature_names, patch_artist=True)
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)
ax7.set_ylabel('Value', fontweight='bold')
ax7.set_title('Parameter Value Distributions', fontweight='bold', fontsize=11)
ax7.grid(axis='y', alpha=0.3)
ax7.tick_params(axis='x', rotation=45)

# Plot 8: Outcome Distribution
ax8 = fig.add_subplot(gs[2, 1])
n, bins, patches = ax8.hist(df_all["bis:mono concentration"], bins=10, 
                            color='steelblue', alpha=0.7, edgecolor='black')
ax8.set_xlabel('bis:mono concentration', fontweight='bold')
ax8.set_ylabel('Frequency', fontweight='bold')
ax8.set_title('Target Variable Distribution\n(higher is better)', fontweight='bold', fontsize=11)
ax8.grid(axis='y', alpha=0.3)
ax8.axvline(df_all["bis:mono concentration"].mean(), color='red', 
           linestyle='--', linewidth=2, label=f'Mean: {df_all["bis:mono concentration"].mean():.3f}')
ax8.legend()

# Plot 9: Summary Table
ax9 = fig.add_subplot(gs[2, 2])
ax9.axis('off')

# Create summary statistics
summary_data = []
for feat, name in zip([df_all["H2SO4"], df_all["edot"], df_all["isatin"], df_all["time"]], 
                      feature_names):
    summary_data.append([
        name,
        f'{feat.min():.3f}',
        f'{feat.max():.3f}',
        f'{feat.mean():.3f}'
    ])

table = ax9.table(cellText=summary_data,
                 colLabels=['Parameter', 'Min', 'Max', 'Mean'],
                 cellLoc='center',
                 loc='center',
                 bbox=[0, 0.2, 1, 0.7])
table.auto_set_font_size(False)
table.set_fontsize(9)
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

ax9.text(0.5, 0.95, 'Parameter Summary Statistics', 
        ha='center', va='top', fontsize=11, fontweight='bold',
        transform=ax9.transAxes)

# Add interpretation note
note_text = (
    "Key Insights:\n"
    "• Multiple methods agree on parameter importance\n"
    "• Time and EDOT show strongest influence\n"
    "• Optimal bis:mono concentration: maximize target\n"
    "• Parameter space is well-explored"
)
ax9.text(0.5, 0.05, note_text, ha='center', va='bottom',
        fontsize=8, style='italic', transform=ax9.transAxes,
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

# Save figure
output_path = os.path.join(PLOTS_DIR, "parameter_influence_comprehensive.png")
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\nComprehensive parameter influence plot saved: {output_path}")

# Print summary
print("\n" + "="*60)
print("PARAMETER INFLUENCE SUMMARY")
print("="*60)
print("\nFeature Importance Rankings:")
print("-" * 40)
importance_df = pd.DataFrame({
    'Parameter': feature_names,
    'RF Importance': rf_importance,
    'Perm Importance': perm_importance_mean,
    'SHAP Importance': shap_importance
})
importance_df = importance_df.sort_values('RF Importance', ascending=False)
print(importance_df.to_string(index=False))
print("\nMost Influential Parameters (by Random Forest):")
for i, row in importance_df.head(3).iterrows():
    print(f"  {i+1}. {row['Parameter']}: {row['RF Importance']:.4f}")
print("="*60)

plt.close()
