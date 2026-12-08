"""Preprocessing: documented, reversible decisions that prepare the data for analysis.

Design principles
-----------------
* The raw frame is never modified; every function returns a new frame.
* No scaling, normalisation or standardisation (original units are preserved).
* Missing numeric values stay missing (available-case analysis). Imputation is
  only used inside the sensitivity analysis, never in the primary results.
* Blank categorical answers are kept as an explicit "Not recorded" level so that
  they stay visible instead of being silently merged into a real answer.
"""

from __future__ import annotations

import pandas as pd

from src.config import CATEGORICAL_WITH_MISSING, CATEGORY_ORDERS, NOT_RECORDED, NUMERIC_COLUMNS


def strip_text(frame: pd.DataFrame) -> pd.DataFrame:
    """Trim surrounding whitespace in text columns (defensive; the supplied file is clean)."""
    out = frame.copy()
    # pandas >= 3 stores text as the "str" dtype; older versions use object.
    for column in out.select_dtypes(include=["object", "string"]).columns:
        out[column] = out[column].str.strip()
    return out


def remove_exact_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop rows that are exact copies of an earlier row. Returns the frame and the number removed."""
    before = len(frame)
    out = frame.drop_duplicates().reset_index(drop=True)
    return out, before - len(out)


def encode_categories(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert categorical columns to ordered pandas Categoricals.

    Ordered categories keep charts and tables in clinical order (e.g. Low -> Very High)
    and allow ordinal trend tests. Columns listed in ``CATEGORICAL_WITH_MISSING`` get an
    extra trailing "Not recorded" level for blank answers.
    """
    out = frame.copy()
    for column, levels in CATEGORY_ORDERS.items():
        if column not in out.columns:
            continue
        if column in CATEGORICAL_WITH_MISSING:
            out[column] = out[column].fillna(NOT_RECORDED)
            levels = levels + [NOT_RECORDED]
        out[column] = pd.Categorical(out[column], categories=levels, ordered=True)
    # Binary numeric outcome for calculations (1 = Hypertension "Yes").
    out["HTN"] = (out["Hypertension"] == "Yes").astype(int)
    return out


def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run the full preprocessing pipeline.

    Returns:
        The processed frame and a small log of what was changed.
    """
    log: dict[str, int] = {"rows_in": len(raw)}
    frame = strip_text(raw)
    frame, n_dupes = remove_exact_duplicates(frame)
    log["duplicates_removed"] = n_dupes
    frame = encode_categories(frame)
    log["rows_out"] = len(frame)
    return frame, log


def missingness_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Missing count and percentage per column, including "Not recorded" categorical levels."""
    rows = []
    for column in frame.columns:
        series = frame[column]
        if isinstance(series.dtype, pd.CategoricalDtype) and NOT_RECORDED in series.cat.categories:
            missing = int((series == NOT_RECORDED).sum())
        else:
            missing = int(series.isna().sum())
        rows.append({"variable": column, "missing": missing, "missing_pct": round(100 * missing / len(frame), 2)})
    table = pd.DataFrame(rows)
    return table[table["missing"] > 0].sort_values("missing", ascending=False).reset_index(drop=True)


def is_missing(frame: pd.DataFrame, column: str) -> pd.Series:
    """Boolean mask of missing values for a column, treating "Not recorded" as missing."""
    series = frame[column]
    if isinstance(series.dtype, pd.CategoricalDtype) and NOT_RECORDED in series.cat.categories:
        return series == NOT_RECORDED
    return series.isna()


def missingness_by_group(frame: pd.DataFrame, column: str, group: str) -> pd.DataFrame:
    """Percentage of ``column`` missing within each level of ``group``."""
    mask = is_missing(frame, column)
    grouped = mask.groupby(frame[group], observed=True)
    return pd.DataFrame({"n": grouped.size(), "missing": grouped.sum(), "missing_pct": (grouped.mean() * 100).round(1)}).reset_index()


def complete_case_counts(frame: pd.DataFrame, columns: list[str]) -> int:
    """Number of rows with no missing value in any of ``columns``."""
    mask = pd.Series(True, index=frame.index)
    for column in columns:
        mask &= ~is_missing(frame, column)
    return int(mask.sum())


def preprocessing_audit(raw: pd.DataFrame, processed: pd.DataFrame) -> pd.DataFrame:
    """Before/after comparison demonstrating what preprocessing did (and did not) change."""
    numeric = [c for c in NUMERIC_COLUMNS if c in raw.columns]
    rows = [
        ("Rows", len(raw), len(processed)),
        ("Columns", raw.shape[1], processed.shape[1]),
        ("Blank categorical cells", int(raw[CATEGORICAL_WITH_MISSING].isna().sum().sum()),
         int(sum((processed[c] == NOT_RECORDED).sum() for c in CATEGORICAL_WITH_MISSING))),
        ("Missing numeric cells", int(raw[numeric].isna().sum().sum()), int(processed[numeric].isna().sum().sum())),
        ("Exact duplicate rows", int(raw.duplicated().sum()), int(processed[raw.columns].duplicated().sum())),
        ("Mean age (years)", round(raw["Age"].mean(), 2), round(processed["Age"].mean(), 2)),
        ("Hypertension prevalence (%)", round(100 * (raw["Hypertension"] == "Yes").mean(), 2),
         round(100 * processed["HTN"].mean(), 2)),
    ]
    return pd.DataFrame(rows, columns=["measure", "before", "after"])
