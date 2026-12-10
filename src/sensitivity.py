"""Missing-data sensitivity analysis.

Question: do the conclusions change depending on how missing values are handled?
Primary analysis keeps blank alcohol answers as "Not recorded". The alternatives
below are not claims about the truth; they bracket plausible assumptions.
"""

from __future__ import annotations

import pandas as pd

from src.config import CATEGORY_ORDERS, NOT_RECORDED
from src.statistics import cochran_armitage_trend, logistic_odds_ratios, prevalence_table

ALCOHOL = "Alcohol_Consumption"

#: Shared adjustment set for the alcohol sensitivity models.
ALCOHOL_FORMULA = "HTN ~ C(Alcohol_Consumption, Treatment('Occasional')) + I(Age/10) + C(Gender)"

ALCOHOL_SCENARIOS: dict[str, str] = {
    "A. Not recorded kept as own group (primary)": "Blanks form a separate 'Not recorded' group; no assumption about their drinking.",
    "B. Complete-case": "Records with blank alcohol are excluded (n falls by 1,368).",
    "C. Blank = lowest observed level": "Assumes blanks are occasional/non-drinkers (plausible because no 'None' option exists).",
    "D. Blank = Heavy (worst case)": "Extreme bound: assumes every blank is a heavy drinker.",
}


def alcohol_scenario_frame(frame: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """Return a copy of ``frame`` with alcohol recoded according to ``scenario``."""
    out = frame.copy()
    levels = CATEGORY_ORDERS[ALCOHOL]
    raw = out[ALCOHOL].astype(str)
    if scenario.startswith("A"):
        return out
    if scenario.startswith("B"):
        out = out[raw != NOT_RECORDED].copy()
        out[ALCOHOL] = pd.Categorical(out[ALCOHOL].astype(str), categories=levels, ordered=True)
        return out
    fill = "Occasional" if scenario.startswith("C") else "Heavy"
    out[ALCOHOL] = pd.Categorical(raw.replace(NOT_RECORDED, fill), categories=levels, ordered=True)
    return out


def alcohol_sensitivity(frame: pd.DataFrame) -> pd.DataFrame:
    """Key alcohol estimates under each missing-data scenario."""
    rows = []
    for scenario, explanation in ALCOHOL_SCENARIOS.items():
        data = alcohol_scenario_frame(frame, scenario)
        prev = prevalence_table(data, ALCOHOL).set_index(ALCOHOL)
        trend = cochran_armitage_trend(data, ALCOHOL)
        ors, info = logistic_odds_ratios(data, ALCOHOL_FORMULA)
        heavy = ors[ors["term"].str.contains(r"\[T\.Heavy\]")].iloc[0]
        rows.append({
            "scenario": scenario,
            "assumption": explanation,
            "n_analysed": int(len(data)),
            "prev_occasional_pct": prev.loc["Occasional", "prevalence_pct"],
            "prev_heavy_pct": prev.loc["Heavy", "prevalence_pct"],
            "trend_z": trend["z"],
            "trend_p": trend["p_value"],
            "heavy_vs_occasional_or": heavy["odds_ratio"],
            "or_ci_low": heavy["ci_low"],
            "or_ci_high": heavy["ci_high"],
            "model_n": info["n_used"],
        })
    return pd.DataFrame(rows)


def group_median_impute(frame: pd.DataFrame, columns: list[str], by: list[str]) -> pd.DataFrame:
    """Fill missing numeric values with the median of their ``by`` group (e.g. age group x gender).

    Used only as a sensitivity check. It preserves group differences better than a
    single overall median but still understates variability, so it is not used for
    the primary results.
    """
    out = frame.copy()
    for column in columns:
        group_median = out.groupby(by, observed=True)[column].transform("median")
        out[column] = out[column].fillna(group_median).fillna(out[column].median())
    return out


def compare_model_under_imputation(frame: pd.DataFrame, formula: str, numeric: list[str],
                                   by: list[str]) -> pd.DataFrame:
    """Fit ``formula`` on complete cases and on group-median-imputed data; return both OR sets side by side."""
    cc_table, cc_info = logistic_odds_ratios(frame, formula)
    imp_table, imp_info = logistic_odds_ratios(group_median_impute(frame, numeric, by), formula)
    merged = cc_table.merge(imp_table, on="term", suffixes=("_cc", "_imputed"))
    merged["or_change_pct"] = 100 * (merged["odds_ratio_imputed"] / merged["odds_ratio_cc"] - 1)
    merged.attrs["n_complete_case"] = cc_info["n_used"]
    merged.attrs["n_imputed"] = imp_info["n_used"]
    return merged
