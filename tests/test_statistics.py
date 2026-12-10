"""Statistical functions checked against hand calculations and reference implementations."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from src.statistics import (
    bh_adjust, chi_square_test, cliffs_delta, cochran_armitage_trend, compare_numeric, hedges_g,
    logistic_odds_ratios, mantel_haenszel, newcombe_diff_ci, prevalence_table, wilson_ci,
)


@pytest.mark.parametrize("k,n", [(8, 10), (0, 25), (25, 25), (1750, 5000)])
def test_wilson_matches_statsmodels(k, n):
    p, lo, hi = wilson_ci(k, n)
    ref_lo, ref_hi = proportion_confint(k, n, method="wilson")
    assert math.isclose(p, k / n)
    assert math.isclose(lo, ref_lo, abs_tol=1e-9) and math.isclose(hi, ref_hi, abs_tol=1e-9)


def test_wilson_known_value_and_edge_cases():
    _, lo, hi = wilson_ci(8, 10)
    assert round(lo, 4) == 0.4902 and round(hi, 4) == 0.9433
    assert all(math.isnan(v) for v in wilson_ci(0, 0))
    with pytest.raises(ValueError):
        wilson_ci(5, 3)


def test_newcombe_matches_published_example():
    # Newcombe (1998), Statistics in Medicine 17, 873-890: 56/70 vs 48/80 -> 0.0524 to 0.3339
    d, lo, hi = newcombe_diff_ci(56, 70, 48, 80)
    assert math.isclose(d, 0.2)
    assert round(lo, 4) == 0.0524 and round(hi, 4) == 0.3339


def test_prevalence_table_counts():
    frame = pd.DataFrame({"g": ["a", "a", "b", "b", "b", None], "HTN": [1, 0, 1, 1, 0, 1]})
    table = prevalence_table(frame, "g").set_index("g")
    assert table.loc["a", "n"] == 2 and table.loc["a", "events"] == 1
    assert math.isclose(table.loc["b", "prevalence_pct"], 200 / 3)
    assert table["n"].sum() == 5  # missing group excluded


def test_chi_square_matches_scipy_and_cramers_v():
    frame = pd.DataFrame({"g": ["a"] * 50 + ["b"] * 50, "HTN": [1] * 30 + [0] * 20 + [1] * 10 + [0] * 40})
    result = chi_square_test(frame, "g")
    chi2, p, _, _ = stats.chi2_contingency([[20, 30], [40, 10]], correction=False)
    assert math.isclose(result["chi2"], chi2) and math.isclose(result["p_value"], p)
    assert math.isclose(result["cramers_v"], math.sqrt(chi2 / 100))
    perfect = pd.DataFrame({"g": ["a"] * 10 + ["b"] * 10, "HTN": [1] * 10 + [0] * 10})
    assert math.isclose(chi_square_test(perfect, "g")["cramers_v"], 1.0)


def test_chi_square_single_category_is_not_estimable():
    frame = pd.DataFrame({"g": ["a"] * 5, "HTN": [1, 0, 1, 0, 1]})
    assert math.isnan(chi_square_test(frame, "g")["p_value"])


def test_cochran_armitage_hand_calculation():
    # n = 10 per group, events 1, 5, 9 -> T = 8, Var = 5, z = 8 / sqrt(5)
    groups = ["low"] * 10 + ["mid"] * 10 + ["high"] * 10
    outcome = [1] * 1 + [0] * 9 + [1] * 5 + [0] * 5 + [1] * 9 + [0] * 1
    frame = pd.DataFrame({"g": pd.Categorical(groups, ["low", "mid", "high"], ordered=True), "HTN": outcome})
    result = cochran_armitage_trend(frame, "g")
    assert math.isclose(result["z"], 8 / math.sqrt(5))
    flat = pd.DataFrame({"g": frame["g"], "HTN": [1, 0] * 15})
    assert abs(cochran_armitage_trend(flat, "g")["z"]) < 1e-12


def test_trend_test_ignores_not_recorded_level():
    cats = ["Low", "High", "Not recorded"]
    frame = pd.DataFrame({"g": pd.Categorical(["Low"] * 10 + ["High"] * 10 + ["Not recorded"] * 10, cats, ordered=True),
                          "HTN": [0] * 10 + [1] * 10 + [1] * 10})
    assert cochran_armitage_trend(frame, "g")["n"] == 20


def test_effect_sizes():
    x, y = np.array([3.0, 4.0]), np.array([1.0, 2.0])
    assert cliffs_delta(x, y) == 1.0
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([2.0, 3.0, 4.0, 5.0])
    g, lo, hi = hedges_g(a, b)
    d = -1 / math.sqrt((3 * np.var(a, ddof=1) + 3 * np.var(b, ddof=1)) / 6)
    assert math.isclose(g, d * (1 - 3 / (4 * 8 - 9)))
    assert lo < g < hi


def test_compare_numeric_uses_available_cases():
    frame = pd.DataFrame({"v": [1.0, 2.0, np.nan, 10.0, 11.0, 12.0], "HTN": [0, 0, 0, 1, 1, 1]})
    result = compare_numeric(frame, "v")
    assert result["n_no"] == 2 and result["n_yes"] == 3
    assert math.isclose(result["mean_diff"], 11.0 - 1.5)


def test_bh_adjust_known_values():
    assert np.allclose(bh_adjust([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])


def _stratified_frame(or_within: bool = True) -> pd.DataFrame:
    rows = []
    # two strata with identical 2x2 tables [[20, 10], [10, 20]] -> OR = 4 in each and overall
    for stratum in ["s1", "s2"]:
        rows += [(stratum, "E", 1)] * 20 + [(stratum, "E", 0)] * 10 + [(stratum, "U", 1)] * 10 + [(stratum, "U", 0)] * 20
    return pd.DataFrame(rows, columns=["stratum", "exp", "HTN"])


def test_mantel_haenszel_equals_crude_without_confounding():
    result = mantel_haenszel(_stratified_frame(), "exp", "E", "U", "stratum")
    assert math.isclose(result["crude_or"], 4.0) and math.isclose(result["mh_or"], 4.0)
    assert result["mh_ci_low"] < 4.0 < result["mh_ci_high"]
    assert result["breslow_day_p"] > 0.99


def test_logistic_odds_ratio_recovers_known_or():
    frame = _stratified_frame()
    table, info = logistic_odds_ratios(frame, "HTN ~ C(exp, Treatment('U'))")
    assert math.isclose(table.loc[0, "odds_ratio"], 4.0, rel_tol=1e-6)
    assert info["n_used"] == 120 and info["converged"]
