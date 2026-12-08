"""Data-quality checks. Functions here *report* problems; they never change the data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    ACC_AHA_STAGE1,
    CATEGORY_ORDERS,
    EXPECTED_COLUMNS,
    NICE_CLINIC,
    NUMERIC_COLUMNS,
    PLAUSIBLE_RANGES,
)


def check_schema(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Compare the columns present with the expected schema."""
    present = list(frame.columns)
    return {
        "missing_columns": [c for c in EXPECTED_COLUMNS if c not in present],
        "unexpected_columns": [c for c in present if c not in EXPECTED_COLUMNS],
    }


def check_numeric_types(frame: pd.DataFrame) -> list[str]:
    """Return numeric columns that pandas did not parse as numbers."""
    return [
        c for c in NUMERIC_COLUMNS
        if c in frame.columns and not pd.api.types.is_numeric_dtype(frame[c])
    ]


def check_categories(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Return, per categorical column, observed values that are not in the expected levels.

    Values are compared exactly, so case or whitespace variants (e.g. "male ") are reported.
    """
    issues: dict[str, list[str]] = {}
    for column, levels in CATEGORY_ORDERS.items():
        if column not in frame.columns:
            continue
        observed = frame[column].dropna().astype(str).unique()
        unexpected = sorted(v for v in observed if v not in levels)
        if unexpected:
            issues[column] = unexpected
    return issues


def check_ranges(frame: pd.DataFrame) -> pd.DataFrame:
    """Count values outside broad physiological plausibility limits for each numeric column."""
    rows = []
    for column, (low, high) in PLAUSIBLE_RANGES.items():
        if column not in frame.columns:
            continue
        values = frame[column]
        rows.append({
            "variable": column,
            "plausible_min": low,
            "plausible_max": high,
            "observed_min": values.min(),
            "observed_max": values.max(),
            "below_range": int((values < low).sum()),
            "above_range": int((values > high).sum()),
        })
    return pd.DataFrame(rows)


def count_exact_duplicates(frame: pd.DataFrame) -> int:
    """Number of rows that exactly repeat an earlier row (all columns identical)."""
    return int(frame.duplicated().sum())


def check_bp_pairs(frame: pd.DataFrame) -> int:
    """Number of records where systolic BP is not greater than diastolic BP (physiologically invalid)."""
    return int((frame["Systolic_BP_mmHg"] <= frame["Diastolic_BP_mmHg"]).sum())


