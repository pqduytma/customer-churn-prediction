"""EDA statistics and plots for the cleaned churn data.

The statistics (``churn_rate_by``, ``tenure_bands``, ``cramers_v``, ...) are pure
functions and covered by tests. The ``plot_*`` functions draw onto a
matplotlib Axes and return it, so the notebook decides the layout and
``save_figure`` writes every figure the same way.

Colours: "Retained" and "Churned" are fixed to two validated categorical slots
(blue, orange) and never swap between charts. Single-series churn-rate bars use
the "Churned" colour. Correlations use a separate blue-grey-red diverging scale.
Text stays in neutral greys, and the grid is recessive.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from scipy.stats import chi2_contingency

RETAINED_COLOR = "#257de0"
CHURNED_COLOR = "#f47230"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e6e6e6"
# Diverging pair for signed values (correlations): blue <-> red with a neutral grey midpoint.
DIVERGING_NEGATIVE = "#257de0"
DIVERGING_MIDPOINT = "#efefef"
DIVERGING_POSITIVE = "#ec4647"
CLASS_LABELS = {0: "Retained", 1: "Churned"}
CLASS_COLORS = {"Retained": RETAINED_COLOR, "Churned": CHURNED_COLOR}

TENURE_BAND_EDGES = (0, 12, 24, 36, 48, 60, 72)


# --------------------------------------------------------------------------- statistics


def churn_rate_by(df: pd.DataFrame, column: str | pd.Series, target: str) -> pd.DataFrame:
    """Customers, churned customers and churn rate per level of ``column``.

    ``column`` may be a column name or a Series aligned with ``df``, e.g. tenure bands.
    """
    groups = df[column] if isinstance(column, str) else column
    grouped = df[target].groupby(groups, observed=True)
    table = pd.DataFrame({"customers": grouped.size(), "churned": grouped.sum()})
    table["churn_rate"] = table["churned"] / table["customers"]
    return table


def tenure_bands(tenure: pd.Series, edges: Sequence[int] = TENURE_BAND_EDGES) -> pd.Series:
    """Bucket tenure into yearly bands: 0-12, 13-24, ... (0 months goes in the first)."""
    labels = [f"{lo + 1 if i else lo}-{hi}" for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))]
    return pd.cut(tenure, bins=list(edges), labels=labels, include_lowest=True).rename("tenure_band")


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Association between two categorical variables, 0 (none) to 1 (perfect).

    Uses the bias-corrected estimator (Bergsma, 2013) so variables with many
    levels are not flattered on small samples.
    """
    table = pd.crosstab(x, y)
    if min(table.shape) < 2:
        return 0.0
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.to_numpy().sum()
    phi2 = chi2 / n
    r, k = table.shape
    phi2_corrected = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    r_corrected = r - (r - 1) ** 2 / (n - 1)
    k_corrected = k - (k - 1) ** 2 / (n - 1)
    denominator = min(k_corrected - 1, r_corrected - 1)
    return float(np.sqrt(phi2_corrected / denominator)) if denominator > 0 else 0.0


def categorical_association(df: pd.DataFrame, columns: Sequence[str], target: str) -> pd.DataFrame:
    """Cramér's V of every categorical column with the target, strongest first."""
    rows = []
    for column in columns:
        rates = churn_rate_by(df, column, target)["churn_rate"]
        rows.append(
            {
                "feature": column,
                "cramers_v": cramers_v(df[column], df[target]),
                "levels": int(df[column].nunique()),
                "min_churn_rate": rates.min(),
                "max_churn_rate": rates.max(),
            }
        )
    return pd.DataFrame(rows).set_index("feature").sort_values("cramers_v", ascending=False)


def numeric_correlations(df: pd.DataFrame, columns: Sequence[str], target: str, method: str) -> pd.DataFrame:
    """Correlation matrix of numerical features and the 0/1 target (``pearson`` or ``spearman``)."""
    return df[[*columns, target]].corr(method=method)


# --------------------------------------------------------------------------- plotting


def apply_style() -> None:
    """Quiet axes, recessive grid, neutral text: call once per notebook/script."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "legend.frameon": False,
            "font.size": 10,
        }
    )


def save_figure(fig: Figure, name: str, figures_dir: Path) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{name}.png"
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    return path


def _class_names(y: pd.Series) -> pd.Series:
    return y.map(CLASS_LABELS)


def plot_churn_counts(y: pd.Series, ax: Axes) -> Axes:
    counts = _class_names(y).value_counts().reindex(["Retained", "Churned"])
    bars = ax.bar(counts.index, counts.to_numpy(), color=[CLASS_COLORS[c] for c in counts.index], width=0.55)
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts], padding=3, color=TEXT_PRIMARY)
    ax.set_ylabel("customers")
    ax.grid(axis="x", visible=False)
    ax.set_title("Customers by churn status")
    return ax


def plot_churn_share(y: pd.Series, ax: Axes) -> Axes:
    """Churn percentage as one 100% bar: two parts of one whole, labelled directly."""
    share = _class_names(y).value_counts(normalize=True).reindex(["Retained", "Churned"])
    left = 0.0
    for label, value in share.items():
        ax.barh([0], [value], left=left, color=CLASS_COLORS[label], height=0.5, edgecolor="white", linewidth=2)
        ax.text(left + value / 2, 0, f"{label}\n{value:.1%}", ha="center", va="center",
                color="white", fontweight="bold")
        left += value
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("Churn percentage")
    return ax


def plot_churn_rate_by(
    table: pd.DataFrame, overall_rate: float, ax: Axes, title: str, horizontal: bool = False
) -> Axes:
    """Bars of churn rate per level (from ``churn_rate_by``), with the overall rate as a reference line."""
    rates = table["churn_rate"].to_numpy()
    counts = table["customers"].to_numpy()
    reference = {"color": TEXT_SECONDARY, "linestyle": "--", "linewidth": 1,
                 "label": f"all customers: {overall_rate:.1%}"}
    if horizontal:
        labels = [f"{level}  (n={n:,})" for level, n in zip(table.index, counts)]
        bars = ax.barh(labels, rates, color=CHURNED_COLOR, height=0.6)
        ax.axvline(overall_rate, **reference)
        ax.xaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_xlim(0, max(rates.max() * 1.2, overall_rate * 1.2))
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("churn rate")
        ax.legend(loc="lower right", fontsize=8)
    else:
        labels = [f"{level}\nn={n:,}" for level, n in zip(table.index, counts)]
        bars = ax.bar(labels, rates, color=CHURNED_COLOR, width=0.6)
        ax.axhline(overall_rate, **reference)
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
        ax.set_ylim(0, max(rates.max() * 1.2, overall_rate * 1.2))
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("churn rate")
        ax.legend(loc="upper right", fontsize=8)
    ax.bar_label(bars, labels=[f"{r:.1%}" for r in rates], padding=3, color=TEXT_PRIMARY, fontsize=9,
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.set_title(title)
    return ax


def plot_numeric_by_churn(df: pd.DataFrame, column: str, target: str, ax: Axes, bins: int = 30) -> Axes:
    """Overlaid per-class density histograms (each class normalised to its own size)."""
    edges = np.histogram_bin_edges(df[column].dropna(), bins=bins)
    for value in (0, 1):
        label = CLASS_LABELS[value]
        values = df.loc[df[target] == value, column].dropna()
        ax.hist(values, bins=edges, density=True, histtype="step", linewidth=2,
                color=CLASS_COLORS[label], label=f"{label} (median {values.median():,.1f})")
    ax.set_title(f"{column} by churn status")
    ax.set_xlabel(column)
    ax.set_ylabel("density")
    ax.legend()
    return ax


def plot_numeric_box_by_churn(df: pd.DataFrame, column: str, target: str, ax: Axes) -> Axes:
    data = [df.loc[df[target] == v, column].dropna() for v in (0, 1)]
    parts = ax.boxplot(data, tick_labels=["Retained", "Churned"], widths=0.5, patch_artist=True,
                       medianprops={"color": TEXT_PRIMARY, "linewidth": 1.5})
    for patch, label in zip(parts["boxes"], ["Retained", "Churned"]):
        patch.set_facecolor(CLASS_COLORS[label])
        patch.set_alpha(0.35)
        patch.set_edgecolor(CLASS_COLORS[label])
    ax.set_title(f"{column}: spread by churn status")
    ax.set_ylabel(column)
    ax.grid(axis="x", visible=False)
    return ax


def plot_category_counts(df: pd.DataFrame, column: str, ax: Axes) -> Axes:
    counts = df[column].value_counts()
    bars = ax.barh(counts.index.astype(str), counts.to_numpy(), color=RETAINED_COLOR, height=0.6)
    ax.bar_label(bars, labels=[f"{v:,}" for v in counts], padding=2, color=TEXT_PRIMARY, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, counts.max() * 1.3)
    ax.grid(axis="y", visible=False)
    ax.set_title(column, fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
    return ax


def plot_correlation_heatmap(corr: pd.DataFrame, ax: Axes, title: str) -> Axes:
    """Diverging blue-grey-red scale centred on 0, values written in every cell."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("diverging", [DIVERGING_NEGATIVE, DIVERGING_MIDPOINT, DIVERGING_POSITIVE])
    image = ax.imshow(corr.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", color=TEXT_PRIMARY, fontsize=9)
    ax.grid(False)
    ax.set_title(title)
    ax.figure.colorbar(image, ax=ax, shrink=0.8)
    return ax
