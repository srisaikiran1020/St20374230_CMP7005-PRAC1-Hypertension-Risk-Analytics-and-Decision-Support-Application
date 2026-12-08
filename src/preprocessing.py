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


