"""Tests for the statistics and plot helpers in src/visualization/eda.py."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src.visualization import eda  # noqa: E402


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Contract": ["M", "M", "M", "M", "Y", "Y", "Y", "Y"],
            "noise": ["a", "b", "a", "b", "a", "b", "a", "b"],
            "tenure": [0, 5, 12, 13, 30, 50, 61, 72],
            "MonthlyCharges": [20.0, 30, 40, 50, 60, 70, 80, 90],
            "Churn": [1, 1, 1, 0, 0, 0, 0, 0],
        }
    )


def test_churn_rate_by_counts_and_rates(frame):
    table = eda.churn_rate_by(frame, "Contract", "Churn")
    assert table.loc["M"].tolist() == [4, 3, 0.75]
    assert table.loc["Y"].tolist() == [4, 0, 0.0]


def test_churn_rate_by_accepts_a_series_of_groups(frame):
    table = eda.churn_rate_by(frame, eda.tenure_bands(frame["tenure"]), "Churn")
    assert table["customers"].sum() == len(frame)


def test_tenure_bands_cover_0_to_72_with_inclusive_edges():
    bands = eda.tenure_bands(pd.Series([0, 1, 12, 13, 24, 72]))
    assert bands.tolist() == ["0-12", "0-12", "0-12", "13-24", "13-24", "61-72"]
    assert list(bands.cat.categories) == ["0-12", "13-24", "25-36", "37-48", "49-60", "61-72"]


def test_cramers_v_is_one_for_identical_and_zero_for_independent():
    x = pd.Series(["a", "b"] * 200)
    assert eda.cramers_v(x, x) == pytest.approx(1.0, abs=0.01)
    independent = pd.Series(["u", "u", "v", "v"] * 100)
    assert eda.cramers_v(x, independent) == pytest.approx(0.0, abs=1e-9)


def test_cramers_v_of_a_constant_is_zero():
    assert eda.cramers_v(pd.Series(["a"] * 10), pd.Series([0, 1] * 5)) == 0.0


def test_categorical_association_ranks_the_informative_feature_first(frame):
    table = eda.categorical_association(frame, ["noise", "Contract"], "Churn")
    assert list(table.index) == ["Contract", "noise"]
    assert table.loc["Contract", "max_churn_rate"] == 0.75


def test_numeric_correlations_include_the_target(frame):
    corr = eda.numeric_correlations(frame, ["tenure", "MonthlyCharges"], "Churn", "spearman")
    assert list(corr.columns) == ["tenure", "MonthlyCharges", "Churn"]
    assert corr.loc["tenure", "Churn"] < 0


def test_every_plot_helper_draws_and_saves(frame, tmp_path):
    eda.apply_style()
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    y = frame["Churn"]
    eda.plot_churn_counts(y, axes[0, 0])
    eda.plot_churn_share(y, axes[0, 1])
    eda.plot_churn_rate_by(eda.churn_rate_by(frame, "Contract", "Churn"), y.mean(), axes[0, 2], "by contract")
    eda.plot_churn_rate_by(eda.churn_rate_by(frame, "noise", "Churn"), y.mean(), axes[0, 3], "h", horizontal=True)
    eda.plot_numeric_by_churn(frame, "MonthlyCharges", "Churn", axes[1, 0])
    eda.plot_numeric_box_by_churn(frame, "MonthlyCharges", "Churn", axes[1, 1])
    eda.plot_category_counts(frame, "Contract", axes[1, 2])
    eda.plot_correlation_heatmap(
        eda.numeric_correlations(frame, ["tenure", "MonthlyCharges"], "Churn", "pearson"), axes[1, 3], "corr"
    )
    path = eda.save_figure(fig, "smoke", tmp_path)
    plt.close(fig)
    assert path.exists() and path.stat().st_size > 10_000
    assert np.isclose(axes[0, 1].get_xlim()[1], 1.0)
