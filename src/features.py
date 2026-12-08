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


def pulse_pressure(systolic: pd.Series, diastolic: pd.Series) -> pd.Series:
    """SBP - DBP (mmHg). Descriptive physiology only; outcome-derived."""
    return systolic - diastolic


def mean_arterial_pressure(systolic: pd.Series, diastolic: pd.Series) -> pd.Series:
    """Estimated MAP = (SBP + 2 x DBP) / 3 (mmHg). Descriptive physiology only; outcome-derived."""
    return (systolic + 2 * diastolic) / 3


def nice_clinic_threshold(systolic: pd.Series, diastolic: pd.Series) -> pd.Series:
    """True when a single reading is at or above the NICE clinic threshold (140/90 mmHg).

    This is *not* a diagnosis: NICE requires ambulatory or home monitoring to confirm.
    """
    sbp, dbp = NICE_CLINIC
    return (systolic >= sbp) | (diastolic >= dbp)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with every engineered feature added."""
    out = frame.copy()
    out["Age_Group"] = age_group(out["Age"])
    out["BMI_Category"] = bmi_category(out["BMI"])
    out["Waist_Risk"] = waist_risk(out["Waist_Circumference_cm"], out["Gender"])
    out["Glucose_Category"] = glucose_category(out["Fasting_Glucose_mg_dL"])
    out["Sleep_Group"] = sleep_group(out["Sleep_Hours"])
    out["Pulse_Pressure_mmHg"] = pulse_pressure(out["Systolic_BP_mmHg"], out["Diastolic_BP_mmHg"])
    out["Mean_Arterial_Pressure_mmHg"] = mean_arterial_pressure(out["Systolic_BP_mmHg"], out["Diastolic_BP_mmHg"]).round(1)
    out["NICE_Clinic_Threshold"] = nice_clinic_threshold(out["Systolic_BP_mmHg"], out["Diastolic_BP_mmHg"])
    # UK reporting units (display only, same information as the US-unit columns).
    out["Glucose_mmol_L"] = (out["Fasting_Glucose_mg_dL"] / GLUCOSE_MG_DL_PER_MMOL_L).round(2)
    out["Cholesterol_mmol_L"] = (out["Cholesterol_mg_dL"] / CHOLESTEROL_MG_DL_PER_MMOL_L).round(2)
    out["Creatinine_umol_L"] = (out["Creatinine_mg_dL"] * CREATININE_UMOL_L_PER_MG_DL).round(1)
    return out
