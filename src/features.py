"""Feature engineering: clinically meaningful derived variables.

All bands use published cut-offs (see ``config.py`` and the notebook, Section 3). No
composite risk score is created because none can be validated on this dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    AGE_BINS, AGE_LABELS, BMI_BINS, BMI_LABELS, CHOLESTEROL_MG_DL_PER_MMOL_L,
    CREATININE_UMOL_L_PER_MG_DL, GLUCOSE_BINS, GLUCOSE_LABELS, GLUCOSE_MG_DL_PER_MMOL_L,
    NICE_CLINIC, SLEEP_BINS, SLEEP_LABELS, WAIST_LABELS, WAIST_THRESHOLDS,
)


def _band(values: pd.Series, bins: list[float], labels: list[str]) -> pd.Series:
    """Left-closed banding (e.g. BMI 25.0 belongs to 'Overweight'); missing stays missing."""
    return pd.cut(values, bins=bins, labels=labels, right=False, ordered=True)


def age_group(age: pd.Series) -> pd.Series:
    return _band(age, AGE_BINS, AGE_LABELS)


def bmi_category(bmi: pd.Series) -> pd.Series:
    return _band(bmi, BMI_BINS, BMI_LABELS)


def glucose_category(glucose_mg_dl: pd.Series) -> pd.Series:
    return _band(glucose_mg_dl, GLUCOSE_BINS, GLUCOSE_LABELS)


def sleep_group(hours: pd.Series) -> pd.Series:
    return _band(hours, SLEEP_BINS, SLEEP_LABELS)


def waist_risk(waist_cm: pd.Series, gender: pd.Series) -> pd.Series:
    """Sex-specific waist-circumference risk band (WHO, 2011)."""
    result = pd.Series(np.nan, index=waist_cm.index, dtype=object)
    for sex, (increased, substantial) in WAIST_THRESHOLDS.items():
        mask = (gender.astype(str) == sex) & waist_cm.notna()
        result[mask] = np.select(
            [waist_cm[mask] >= substantial, waist_cm[mask] >= increased],
            [WAIST_LABELS[2], WAIST_LABELS[1]],
            default=WAIST_LABELS[0],
        )
    return pd.Categorical(result, categories=WAIST_LABELS, ordered=True)


