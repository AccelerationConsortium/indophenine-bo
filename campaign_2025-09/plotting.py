"""
Plotting utilities for indophenine-bo.

All plotting dependencies are imported inside functions to avoid import-time
failures when plotting backends are not installed.
"""

from __future__ import annotations

from typing import List, Dict, Any

import numpy as np


def _set_style():
    # Local imports so importing this module doesn't require matplotlib/seaborn
    import seaborn as sns  # type: ignore

    sns.set_theme(style="whitegrid")
    sns.set_palette("husl")


def plot_importance_from_history(
    historical_experiments: List[Dict[str, Any]],
    param_names: List[str],
    param_units: List[str],
) -> None:
    """
    Correlation-based parameter importance and key-parameter scatter from
    historical experiments.
    """
    import matplotlib.pyplot as plt  # type: ignore

    _set_style()

    if len(historical_experiments) < 3:
        return

    X_hist = []
    y_hist = []
    for exp in historical_experiments:
        X_hist.append([exp[p] for p in param_names])
        y_hist.append(exp["outcome"])

    X_hist = np.array(X_hist)
    y_hist = np.array(y_hist)

    # Absolute correlation per parameter
    correlations = [
        abs(np.corrcoef(X_hist[:, i], y_hist)[0, 1]) for i in range(len(param_names))
    ]
    param_labels = [
        f"{name.upper()} ({unit})" for name, unit in zip(param_names, param_units)
    ]

    colours = ["#2E8B57", "#4169E1", "#DC143C", "#FF8C00", "#9932CC"]
    edge_colours = ["#1F5F3F", "#2F4F8F", "#8B0000", "#FF4500", "#6A1B9A"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Bar chart of importances
    bars = ax1.bar(
        param_labels,
        correlations,
        color=colours[: len(param_labels)],
        alpha=0.8,
        edgecolor=edge_colours[: len(param_labels)],
        linewidth=2,
    )
    ax1.set_ylabel("Absolute Correlation with bis:mono Ratio", fontweight="bold")
    ax1.set_title(
        "Parameter Importance Analysis\n(Historical Data)", fontweight="bold", pad=20
    )
    ax1.grid(True, alpha=0.3, linestyle="--")
    ax1.set_ylim(0, max(correlations) * 1.1 if len(correlations) else 1)
    plt.setp(ax1.get_xticklabels(), rotation=45, ha="right")

    for bar, corr in zip(bars, correlations):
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

    # Scatter for most important parameter
    most_idx = int(np.argmax(correlations))
    most_label = param_labels[most_idx]

    scatter = ax2.scatter(
        X_hist[:, most_idx],
        y_hist,
        c=y_hist,
        cmap="viridis",
        s=100,
        alpha=0.8,
        edgecolors="black",
        linewidth=1.5,
    )
    ax2.set_xlabel(most_label, fontweight="bold")
    ax2.set_ylabel("bis:mono Ratio", fontweight="bold")
    ax2.set_title(
        f"Key Parameter Relationship\n{most_label}", fontweight="bold", pad=20
    )
    ax2.grid(True, alpha=0.3, linestyle="--")
    cbar = plt.colorbar(scatter, ax=ax2)
    cbar.set_label("bis:mono Ratio", fontweight="bold")

    # Optional trend line if scipy available
    try:
        from scipy import stats  # type: ignore

        slope, intercept, r_value, p_value, std_err = stats.linregress(
            X_hist[:, most_idx], y_hist
        )
        line_x = np.linspace(X_hist[:, most_idx].min(), X_hist[:, most_idx].max(), 100)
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
    except Exception:
        pass

    plt.tight_layout()
    plt.savefig("plots/importance_analysis.png")
    plt.close()


def plot_parameter_space_coverage(
    historical_experiments: List[Dict[str, Any]],
    df_suggestions,
) -> None:
    """Reproduce the 2x2 coverage panel (EDOT-Isatin, Toluene-Time, Volume hist, Ranges)."""
    import matplotlib.pyplot as plt  # type: ignore

    _set_style()

    ehist = np.array(
        [
            [exp["h2so4"], exp["edot"], exp["isatin"], exp["toluene"], exp["time"]]
            for exp in historical_experiments
        ]
    )

    new_data = (
        np.array(
            [
                [row["h2so4"], row["edot"], row["isatin"], row["toluene"], row["time"]]
                for _, row in df_suggestions.iterrows()
            ]
        )
        if len(df_suggestions) > 0
        else np.empty((0, 5))
    )

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

    # 1) EDOT vs Isatin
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

    # 2) Toluene vs Time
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

    # 3) Volume distribution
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

    # 4) Parameter ranges comparison
    param_names = ["H₂SO₄", "EDOT", "Isatin", "Toluene", "Time"]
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
        x - width / 2,
        hist_ranges,
        width,
        label="Historical range",
        color="blue",
        alpha=0.7,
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
    plt.savefig("plots/parameter_coverage.png")
    plt.close()


def plot_simplified_exploration(
    historical_experiments: List[Dict[str, Any]],
    df_suggestions,
) -> None:
    """2x2 panel: Acid vs EDOT, Time vs performance, Coverage stacked bars, Fixed volume check."""
    import matplotlib.pyplot as plt  # type: ignore

    _set_style()

    hist_data = []
    outcomes = []
    for exp in historical_experiments:
        hist_data.append(
            [exp["h2so4"], exp["edot"], exp["isatin"], exp["toluene"], exp["time"]]
        )
        outcomes.append(exp["outcome"])
    hist_data = np.array(hist_data)
    outcomes = np.array(outcomes)

    if len(df_suggestions) > 0:
        valid_suggestions = df_suggestions.copy()
        new_data = np.array(
            [
                [row["h2so4"], row["edot"], row["isatin"], row["toluene"], row["time"]]
                for _, row in valid_suggestions.iterrows()
            ]
        )
    else:
        new_data = np.empty((0, 5))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Parameter Space Exploration: Key Relationships", fontsize=16, fontweight="bold"
    )

    # 1) H2SO4 vs EDOT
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

    # 2) Time vs performance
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

    # 3) Coverage stacked bars
    ax3 = axes[1, 0]
    names = ["H₂SO₄", "EDOT", "Isatin", "Toluene", "Time"]
    bounds = [(0.08, 0.18), (0.0, 2.5), (0.0, 2.5), (0.0, 2.0), (0.5, 5.0)]
    historical_coverage = []
    new_coverage = []
    for i, (_, b) in enumerate(zip(names, bounds)):
        if len(hist_data) > 0:
            hist_range = hist_data[:, i].max() - hist_data[:, i].min()
            total_range = b[1] - b[0]
            hist_cov = (hist_range / total_range) * 100
            historical_coverage.append(hist_cov)
            if len(new_data) > 0:
                combined = np.concatenate([hist_data[:, i], new_data[:, i]])
                new_range = combined.max() - combined.min()
                new_cov = (new_range / total_range) * 100
                new_coverage.append(max(new_cov - hist_cov, 0))
            else:
                new_coverage.append(0)
        else:
            historical_coverage.append(0)
            new_coverage.append(0)

    x_pos = np.arange(len(names))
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
    ax3.set_xticklabels(names)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis="y")

    for bar1, bar2 in zip(bars1, bars2):
        total_height = bar1.get_height() + bar2.get_height()
        if total_height > 5:
            ax3.text(
                bar1.get_x() + bar1.get_width() / 2.0,
                total_height + 1,
                f"{total_height:.0f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

    # 4) Fixed volume check
    ax4 = axes[1, 1]
    if len(df_suggestions) > 0:
        volumes = df_suggestions["volume"].values
        predictions = (
            df_suggestions["predicted"].values
            if "predicted" in df_suggestions.columns
            else [1.0] * len(volumes)
        )
        ax4.scatter(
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
    plt.savefig("plots/exploration_visualization.png")
    plt.close()
