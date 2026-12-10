"""Cohort filtering, summaries and comparisons used by the interactive application."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from src.config import LIMITED_N, MIN_CELL_N, MIN_RELIABLE_N
from src.statistics import newcombe_diff_ci, prevalence_table, wilson_ci


@dataclass
class CohortFilter:
    """A population cohort definition. ``None`` / empty means "no restriction"."""

    age_range: tuple[float, float] | None = None
    categories: dict[str, list[str]] = field(default_factory=dict)

    def describe(self) -> str:
        parts = []
        if self.age_range is not None:
            parts.append(f"age {self.age_range[0]:g}-{self.age_range[1]:g}")
        for column, levels in self.categories.items():
            if levels:
                parts.append(f"{column.replace('_', ' ').lower()}: {', '.join(levels)}")
        return "; ".join(parts) if parts else "whole population"


def apply_filter(frame: pd.DataFrame, cohort: CohortFilter) -> pd.DataFrame:
    """Return the rows of ``frame`` that belong to ``cohort``.

    Raises:
        KeyError: if a filter refers to a column that does not exist.
    """
    mask = pd.Series(True, index=frame.index)
    if cohort.age_range is not None:
        low, high = cohort.age_range
        mask &= frame["Age"].between(low, high, inclusive="both")
    for column, levels in cohort.categories.items():
        if column not in frame.columns:
            raise KeyError(f"Unknown filter column: {column}")
        if levels:
            mask &= frame[column].astype(str).isin([str(v) for v in levels])
    return frame[mask]


def reliability(n: int) -> str:
    """Classify how much weight an estimate from ``n`` records can bear."""
    if n == 0:
        return "empty"
    if n < MIN_RELIABLE_N:
        return "insufficient"
    if n < LIMITED_N:
        return "limited"
    return "adequate"


def cohort_summary(frame: pd.DataFrame) -> dict[str, float | int | str]:
    """Size, hypertension prevalence (Wilson CI) and basic descriptors of a cohort."""
    n = len(frame)
    events = int(frame["HTN"].sum()) if n else 0
    p, lo, hi = wilson_ci(events, n)
    return {
        "n": n,
        "events": events,
        "prevalence_pct": 100 * p if n else math.nan,
        "ci_low_pct": 100 * lo if n else math.nan,
        "ci_high_pct": 100 * hi if n else math.nan,
        "median_age": float(frame["Age"].median()) if n else math.nan,
        "female_pct": float(100 * (frame["Gender"].astype(str) == "Female").mean()) if n else math.nan,
        "median_bmi": float(frame["BMI"].median()) if n else math.nan,
        "reliability": reliability(n),
    }


def compare_cohorts(cohort_a: pd.DataFrame, cohort_b: pd.DataFrame) -> dict[str, float | int | bool]:
    """Compare prevalence between two cohorts (A - B) with a Newcombe 95% CI.

    Overlap (records in both cohorts) is reported because the CI assumes independent
    groups; when cohorts overlap the interval is only approximate.
    """
    overlap = int(len(cohort_a.index.intersection(cohort_b.index)))
    diff, lo, hi = newcombe_diff_ci(int(cohort_a["HTN"].sum()), len(cohort_a), int(cohort_b["HTN"].sum()), len(cohort_b))
    return {
        "difference_pp": 100 * diff if not math.isnan(diff) else math.nan,
        "ci_low_pp": 100 * lo if not math.isnan(lo) else math.nan,
        "ci_high_pp": 100 * hi if not math.isnan(hi) else math.nan,
        "overlap": overlap,
        "overlapping": overlap > 0,
        "identical": overlap == len(cohort_a) == len(cohort_b),
        "ci_excludes_zero": (not math.isnan(lo)) and (lo > 0 or hi < 0),
    }


def two_way_prevalence(frame: pd.DataFrame, row: str, column: str, min_n: int = MIN_CELL_N) -> pd.DataFrame:
    """Prevalence for every combination of two categorical variables.

    Cells with fewer than ``min_n`` records are flagged ``suppressed`` so they are not
    over-interpreted (their prevalence is kept for transparency in exports).
    """
    table = prevalence_table(frame, [row, column])
    table["suppressed"] = table["n"] < min_n
    return table
