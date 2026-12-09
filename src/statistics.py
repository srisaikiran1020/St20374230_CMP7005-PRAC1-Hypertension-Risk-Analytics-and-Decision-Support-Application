"""Statistical methods. Every number reported in the notebook and app is computed here.

Conventions
-----------
* ``outcome`` is the 0/1 column ``HTN`` (1 = dataset label "Yes").
* All confidence intervals are two-sided 95% unless stated.
* Results are returned as plain dicts / DataFrames so they can be tested and displayed.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import NOT_RECORDED

Z_95 = 1.959963984540054


# --------------------------------------------------------------------------- proportions
def wilson_ci(events: int, n: int, z: float = Z_95) -> tuple[float, float, float]:
    """Proportion and Wilson score interval (Wilson, 1927). Returns NaNs when ``n`` is 0."""
    if n <= 0:
        return (math.nan, math.nan, math.nan)
    if events < 0 or events > n:
        raise ValueError("events must lie between 0 and n")
    p = events / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def newcombe_diff_ci(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Difference in proportions (p1 - p2) with Newcombe's hybrid score interval (method 10, 1998)."""
    p1, l1, u1 = wilson_ci(k1, n1)
    p2, l2, u2 = wilson_ci(k2, n2)
    if math.isnan(p1) or math.isnan(p2):
        return (math.nan, math.nan, math.nan)
    d = p1 - p2
    lower = d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    upper = d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return (d, lower, upper)


def prevalence_table(frame: pd.DataFrame, group: str | Sequence[str], outcome: str = "HTN") -> pd.DataFrame:
    """Hypertension prevalence (%) with Wilson 95% CI for each level of ``group``.

    Missing group values are excluded; empty category levels are dropped.
    """
    groups = [group] if isinstance(group, str) else list(group)
    data = frame.dropna(subset=groups)
    agg = data.groupby(groups, observed=True)[outcome].agg(n="size", events="sum").reset_index()
    cis = [wilson_ci(int(e), int(n)) for e, n in zip(agg["events"], agg["n"])]
    agg["prevalence_pct"] = [100 * c[0] for c in cis]
    agg["ci_low_pct"] = [100 * c[1] for c in cis]
    agg["ci_high_pct"] = [100 * c[2] for c in cis]
    return agg


# --------------------------------------------------------------------------- categorical tests
def _known_values(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Rows where ``column`` is neither missing nor "Not recorded" (used for hypothesis tests)."""
    data = frame.dropna(subset=[column])
    return data[data[column].astype(str) != NOT_RECORDED]


def chi_square_test(frame: pd.DataFrame, column: str, outcome: str = "HTN") -> dict[str, float]:
    """Pearson chi-square test of independence with Cramer's V.

    "Not recorded" answers are excluded. Reports the smallest expected count so the
    large-sample assumption can be checked (all expected counts >= 5 is the usual rule).
    """
    data = _known_values(frame, column)
    table = pd.crosstab(data[column], data[outcome])
    table = table.loc[table.sum(axis=1) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return {"chi2": math.nan, "dof": 0, "p_value": math.nan, "cramers_v": math.nan,
                "min_expected": math.nan, "n": int(table.values.sum())}
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    n = table.values.sum()
    v = math.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {"chi2": float(chi2), "dof": int(dof), "p_value": float(p), "cramers_v": float(v),
            "min_expected": float(expected.min()), "n": int(n)}


def cochran_armitage_trend(frame: pd.DataFrame, column: str, outcome: str = "HTN",
                           scores: Sequence[float] | None = None) -> dict[str, float]:
    """Cochran-Armitage test for a linear trend in proportions across ordered groups.

    Uses equally spaced scores (0, 1, 2, ...) in category order unless ``scores`` is given.
    "Not recorded" answers are excluded because they have no position in the ordering.
    """
    data = _known_values(frame, column)
    grouped = data.groupby(column, observed=True)[outcome].agg(["size", "sum"])
    n_i = grouped["size"].to_numpy(dtype=float)
    r_i = grouped["sum"].to_numpy(dtype=float)
    t = np.arange(len(n_i), dtype=float) if scores is None else np.asarray(scores, dtype=float)
    if len(n_i) < 2:
        return {"z": math.nan, "p_value": math.nan, "n": int(n_i.sum())}
    n, r = n_i.sum(), r_i.sum()
    p_bar = r / n
    t_stat = np.sum(t * (r_i - n_i * p_bar))
    var = p_bar * (1 - p_bar) * (np.sum(n_i * t**2) - np.sum(n_i * t) ** 2 / n)
    z = t_stat / math.sqrt(var)
    return {"z": float(z), "p_value": float(2 * stats.norm.sf(abs(z))), "n": int(n)}


def describe_strength_v(v: float) -> str:
    """Plain-English label for Cramer's V (Cohen, 1988 conventions for small tables)."""
    if math.isnan(v):
        return "not estimable"
    if v < 0.1:
        return "negligible"
    if v < 0.3:
        return "weak"
    if v < 0.5:
        return "moderate"
    return "strong"


# --------------------------------------------------------------------------- numeric comparisons
def hedges_g(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Hedges' g (bias-corrected standardised mean difference, x - y) with approximate 95% CI."""
    n1, n2 = len(x), len(y)
    s_pooled = math.sqrt(((n1 - 1) * np.var(x, ddof=1) + (n2 - 1) * np.var(y, ddof=1)) / (n1 + n2 - 2))
    d = (np.mean(x) - np.mean(y)) / s_pooled
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    g = j * d
    se = math.sqrt((n1 + n2) / (n1 * n2) + g**2 / (2 * (n1 + n2)))
    return (float(g), float(g - Z_95 * se), float(g + Z_95 * se))


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta: P(X > Y) - P(X < Y), a rank-based effect size (derived from Mann-Whitney U)."""
    u = stats.mannwhitneyu(x, y, alternative="two-sided").statistic
    return float(2 * u / (len(x) * len(y)) - 1)


def compare_numeric(frame: pd.DataFrame, column: str, outcome: str = "HTN") -> dict[str, float]:
    """Compare a numeric variable between outcome groups (1 vs 0) using available cases.

    Reports Welch's t-test (robust to unequal variances) and the Mann-Whitney U test
    (no normality assumption), with Hedges' g and Cliff's delta as effect sizes.
    """
    data = frame[[column, outcome]].dropna()
    x = data.loc[data[outcome] == 1, column].to_numpy(dtype=float)
    y = data.loc[data[outcome] == 0, column].to_numpy(dtype=float)
    welch = stats.ttest_ind(x, y, equal_var=False)
    mwu = stats.mannwhitneyu(x, y, alternative="two-sided")
    g, g_lo, g_hi = hedges_g(x, y)
    return {
        "variable": column, "n_yes": len(x), "n_no": len(y),
        "mean_yes": float(np.mean(x)), "mean_no": float(np.mean(y)),
        "sd_yes": float(np.std(x, ddof=1)), "sd_no": float(np.std(y, ddof=1)),
        "median_yes": float(np.median(x)), "median_no": float(np.median(y)),
        "mean_diff": float(np.mean(x) - np.mean(y)),
        "welch_t": float(welch.statistic), "welch_p": float(welch.pvalue),
        "mwu_p": float(mwu.pvalue), "hedges_g": g, "g_ci_low": g_lo, "g_ci_high": g_hi,
        "cliffs_delta": cliffs_delta(x, y),
        "skew_yes": float(stats.skew(x)), "skew_no": float(stats.skew(y)),
    }


def describe_strength_g(g: float) -> str:
    """Plain-English label for |g| (Cohen, 1988): 0.2 small, 0.5 medium, 0.8 large."""
    g = abs(g)
    if g < 0.2:
        return "negligible"
    if g < 0.5:
        return "small"
    if g < 0.8:
        return "medium"
    return "large"


def spearman_matrix(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Pairwise Spearman rank correlations (pairwise-complete observations)."""
    return frame[columns].corr(method="spearman")


# --------------------------------------------------------------------------- multiplicity
def bh_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg false-discovery-rate adjusted p-values (1995)."""
    p = np.asarray(p_values, dtype=float)
    return multipletests(p, method="fdr_bh")[1]


# --------------------------------------------------------------------------- confounding
def mantel_haenszel(frame: pd.DataFrame, exposure: str, exposed_level: str, reference_level: str,
                    strata: str, outcome: str = "HTN") -> dict[str, float]:
    """Crude and Mantel-Haenszel (stratum-adjusted) odds ratios for one exposure contrast.

    Strata with an empty row or column are dropped. Breslow-Day tests whether the OR
    is homogeneous across strata (a small p suggests effect modification).
    """
    data = frame[frame[exposure].isin([exposed_level, reference_level])].dropna(subset=[strata])
    tables = []
    for _, stratum in data.groupby(strata, observed=True):
        exp = stratum[exposure] == exposed_level
        a = int(((stratum[outcome] == 1) & exp).sum())
        b = int(((stratum[outcome] == 0) & exp).sum())
        c = int(((stratum[outcome] == 1) & ~exp).sum())
        d = int(((stratum[outcome] == 0) & ~exp).sum())
        if min(a + b, c + d, a + c, b + d) > 0:
            tables.append(np.array([[a, b], [c, d]]))
    exp_all = data[exposure] == exposed_level
    a, b = int(((data[outcome] == 1) & exp_all).sum()), int(((data[outcome] == 0) & exp_all).sum())
    c, d = int(((data[outcome] == 1) & ~exp_all).sum()), int(((data[outcome] == 0) & ~exp_all).sum())
    crude_or = (a * d) / (b * c) if b * c > 0 else math.nan
    crude_se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d) if min(a, b, c, d) > 0 else math.nan
    st = StratifiedTable(tables)
    lo, hi = st.oddsratio_pooled_confint()
    return {
        "crude_or": crude_or,
        "crude_ci_low": math.exp(math.log(crude_or) - Z_95 * crude_se),
        "crude_ci_high": math.exp(math.log(crude_or) + Z_95 * crude_se),
        "mh_or": float(st.oddsratio_pooled), "mh_ci_low": float(lo), "mh_ci_high": float(hi),
        "mh_p_value": float(st.test_null_odds().pvalue),
        "breslow_day_p": float(st.test_equal_odds().pvalue),
        "n": int(len(data)), "strata_used": len(tables),
    }


# --------------------------------------------------------------------------- regression (explanatory)
def logistic_odds_ratios(frame: pd.DataFrame, formula: str) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit an explanatory logistic regression and return odds ratios with 95% CIs.

    Rows with any missing value in the model variables are excluded (complete-case).
    This is used to describe *adjusted population-level associations*; it is not a
    prediction model and is never applied to individual patients.
    """
    data = frame.copy()
    # Empty category levels (e.g. an unused "Not recorded") would create all-zero dummy
    # columns and a singular design matrix, so they are dropped before fitting.
    for column in data.columns:
        if isinstance(data[column].dtype, pd.CategoricalDtype):
            data[column] = data[column].cat.remove_unused_categories()
    model = smf.logit(formula, data=data).fit(disp=False, maxiter=200)
    conf = model.conf_int()
    table = pd.DataFrame({
        "term": model.params.index,
        "odds_ratio": np.exp(model.params.values),
        "ci_low": np.exp(conf[0].values),
        "ci_high": np.exp(conf[1].values),
        "p_value": model.pvalues.values,
    })
    table = table[table["term"] != "Intercept"].reset_index(drop=True)
    info = {
        "n_used": int(model.nobs),
        "events": int(model.model.endog.sum()),
        "pseudo_r2": float(model.prsquared),
        "llr_p_value": float(model.llr_pvalue),
        "aic": float(model.aic),
        "converged": bool(model.mle_retvals.get("converged", False)),
    }
    return table, info


def variance_inflation(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Variance inflation factors for numeric predictors (complete cases); > 5 suggests collinearity."""
    data = frame[columns].dropna().astype(float)
    design = np.column_stack([np.ones(len(data)), data.to_numpy()])
    vif = [variance_inflation_factor(design, i + 1) for i in range(len(columns))]
    return pd.DataFrame({"variable": columns, "vif": vif})
