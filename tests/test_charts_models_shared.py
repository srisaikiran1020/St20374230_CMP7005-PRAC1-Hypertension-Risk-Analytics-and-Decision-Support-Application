"""Tests for the chart builders, the model term labels and the app's formatting helpers."""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from src import charts, figures  # noqa: E402
from src.cohorts import two_way_prevalence  # noqa: E402
from src.models import readable_term  # noqa: E402
from src.preprocessing import missingness_table  # noqa: E402
from src.statistics import prevalence_table  # noqa: E402
from views.shared import fmt_p, fmt_pct, interpret_prevalence  # noqa: E402


def _or_table() -> pd.DataFrame:
    return pd.DataFrame({
        "label": ["Salt: High vs Normal", "Activity: Active vs Moderate", "Smoking: Current vs Never"],
        "odds_ratio": [2.0, 0.6, 1.1],
        "ci_low": [1.5, 0.4, 0.8],
        "ci_high": [2.7, 0.9, 1.5],
        "p_value": [0.001, 0.01, 0.5],
    })


# --------------------------------------------------------------------------- Plotly charts
def test_prevalence_bars_has_one_bar_per_group(processed_small):
    table = prevalence_table(processed_small, "Gender")
    fig = charts.prevalence_bars(table, "Gender", "By gender", reference_pct=50.0)
    assert len(fig.data) == 1
    assert list(fig.data[0].x) == ["Female", "Male"]
    assert fig.layout.title.text == "By gender"


def test_prevalence_bars_fades_small_groups(processed_small):
    table = prevalence_table(processed_small, "Gender")
    fig = charts.prevalence_bars(table, "Gender", "By gender", min_n=30)
    # Every group in the small fixture has fewer than 30 records, so all bars are faded.
    assert all(opacity == 0.45 for opacity in fig.data[0].marker.opacity)


def test_prevalence_bars_split_by_gender(processed_small):
    table = prevalence_table(processed_small, ["Age_Group", "Gender"])
    fig = charts.prevalence_bars(table, "Age_Group", "Age and gender", colour_by="Gender")
    assert {trace.name for trace in fig.data} == {"Female", "Male"}
    assert fig.layout.showlegend is True


def test_simple_charts_build(processed_small):
    assert len(charts.distribution_by_htn(processed_small, "BMI", "BMI").data) == 2
    assert len(charts.age_histogram(processed_small, "Age").data) == 2
    assert sum(charts.category_counts(processed_small, "Salt_Intake", "Salt").data[0].x) == len(processed_small)
    missing = missingness_table(processed_small)
    assert len(charts.missingness_bars(missing, "Missing").data[0].y) == len(missing)


def test_bp_scatter_samples_large_frames(processed_small):
    fig = charts.bp_scatter(processed_small, "BP", max_points=4)
    assert sum(len(trace.x) for trace in fig.data) == 4


def test_heatmap_hides_small_cells(processed_small):
    table = two_way_prevalence(processed_small, "Gender", "Salt_Intake", min_n=30)
    fig = charts.prevalence_heatmap(table, "Gender", "Salt_Intake", "Gender by salt")
    # Every cell is below 30 records, so no colour values are shown.
    assert all(math.isnan(v) for row in fig.data[0].z for v in row)


def test_forest_plot_colours_by_direction():
    fig = charts.forest_plot(_or_table(), "Adjusted ORs")
    assert fig.layout.xaxis.type == "log"
    assert len(fig.data[0].x) == 3


# --------------------------------------------------------------------------- matplotlib figures
def test_notebook_figures_draw(processed_small):
    fig, axes = plt.subplots(1, 3)
    figures.prevalence_ax(axes[0], prevalence_table(processed_small, "Gender"), "Gender", "Gender")
    figures.forest_ax(axes[1], _or_table(), "ORs")
    figures.heatmap_ax(axes[2], two_way_prevalence(processed_small, "Gender", "Salt_Intake", min_n=1),
                       "Gender", "Salt_Intake", "Heatmap")
    assert [ax.get_title(loc="left") for ax in axes] == ["Gender", "ORs", "Heatmap"]
    plt.close(fig)


# --------------------------------------------------------------------------- model labels
@pytest.mark.parametrize("term,expected", [
    ("I(Age / 10)", "Age (per 10 years)"),
    ("C(Salt_Intake, Treatment('Normal'))[T.Very High]", "Salt: Very High vs Normal"),
    ("C(Gender)[T.Male]", "Gender: Male vs Female"),
    ("C(Family_History_HTN)[T.Yes]", "Family history: Yes vs No"),
    ("Intercept", "Intercept"),
])
def test_readable_term(term, expected):
    assert readable_term(term) == expected


# --------------------------------------------------------------------------- app formatting
def test_fmt_pct():
    assert fmt_pct(35.04) == "35.0%"
    assert fmt_pct(12.345, digits=2) == "12.35%"
    assert fmt_pct(math.nan) == "–"
    assert fmt_pct(None) == "–"


def test_fmt_p():
    assert fmt_p(0.0001) == "p < 0.001"
    assert fmt_p(0.0456) == "p = 0.046"
    assert fmt_p(math.nan) == "not estimable"


def test_interpret_prevalence_for_tiny_groups(processed_small):
    table = prevalence_table(processed_small, "Gender")
    text = interpret_prevalence(table, "Gender", {}, None, len(processed_small))
    assert "fewer than 30 records" in text


def test_interpret_prevalence_names_highest_and_lowest():
    table = pd.DataFrame({
        "Gender": ["Female", "Male"], "n": [100, 100], "events": [20, 40],
        "prevalence_pct": [20.0, 40.0], "ci_low_pct": [13.0, 31.0], "ci_high_pct": [29.0, 50.0],
    })
    text = interpret_prevalence(table, "Gender", {"p_value": 0.002, "cramers_v": 0.21}, None, 200)
    assert "20.0%" in text and "40.0%" in text and "20.0 percentage points" in text
    assert "not describe the risk for any individual" in text
