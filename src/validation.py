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


def derive_acc_aha_category(systolic: pd.Series, diastolic: pd.Series) -> pd.Series:
    """Classify readings using the ACC/AHA 2017 categories (Whelton et al., 2018)."""
    stage1_sbp, stage1_dbp = ACC_AHA_STAGE1
    stage2_sbp, stage2_dbp = NICE_CLINIC  # ACC/AHA stage 2 begins at 140/90
    conditions = [
        (systolic >= stage2_sbp) | (diastolic >= stage2_dbp),
        (systolic >= stage1_sbp) | (diastolic >= stage1_dbp),
        systolic >= 120,
    ]
    choices = ["Stage 2 Hypertension", "Stage 1 Hypertension", "Elevated"]
    return pd.Series(np.select(conditions, choices, default="Normal"), index=systolic.index)


def audit_label_derivation(frame: pd.DataFrame) -> dict[str, object]:
    """Test whether BP_Category and Hypertension are fully determined by the BP readings.

    Returns the number of disagreements between the supplied category and an
    independent re-derivation, plus the BP_Category x Hypertension cross-tabulation.
    """
    derived = derive_acc_aha_category(frame["Systolic_BP_mmHg"], frame["Diastolic_BP_mmHg"])
    derived_htn = derived.isin(["Stage 1 Hypertension", "Stage 2 Hypertension"]).map({True: "Yes", False: "No"})
    crosstab = pd.crosstab(
        pd.Categorical(frame["BP_Category"], categories=CATEGORY_ORDERS["BP_Category"]),
        frame["Hypertension"],
        rownames=["BP_Category"],
        colnames=["Hypertension"],
    )
    return {
        "category_mismatches": int((derived != frame["BP_Category"]).sum()),
        "label_mismatches": int((derived_htn != frame["Hypertension"]).sum()),
        "crosstab": crosstab,
    }


def quality_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """One-row-per-column overview: type, missing count/percentage and number of distinct values."""
    return pd.DataFrame({
        "dtype": frame.dtypes.astype(str),
        "non_missing": frame.notna().sum(),
        "missing": frame.isna().sum(),
        "missing_pct": (frame.isna().mean() * 100).round(2),
        "distinct_values": frame.nunique(dropna=True),
    }).rename_axis("variable").reset_index()
