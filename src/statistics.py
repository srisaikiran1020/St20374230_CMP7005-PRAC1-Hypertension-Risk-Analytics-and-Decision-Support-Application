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


