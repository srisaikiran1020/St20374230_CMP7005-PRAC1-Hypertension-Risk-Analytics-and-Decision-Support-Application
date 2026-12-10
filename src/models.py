"""The pre-specified explanatory model, shared by the notebook and the app.

Outcome-defining variables (SBP, DBP, BP category and anything derived from them)
are deliberately excluded. Continuous predictors are scaled to clinically
interpretable units *inside the formula* (e.g. per 10 years); the data
themselves are never rescaled.
"""

from __future__ import annotations

import re

import pandas as pd

from src.config import NOT_RECORDED
from src.statistics import logistic_odds_ratios

MAIN_MODEL_FORMULA: str = (
    "HTN ~ I(Age/10) + C(Gender) + I(BMI/5)"
    " + C(Salt_Intake, Treatment('Normal')) + C(Physical_Activity, Treatment('Moderate'))"
    " + C(Smoking_Status) + C(Alcohol_Consumption, Treatment('Occasional'))"
    " + C(Stress_Level, Treatment('Low')) + Sleep_Hours + C(Family_History_HTN)"
    " + I(Fasting_Glucose_mg_dL/10) + I(Cholesterol_mg_dL/20) + I(Creatinine_mg_dL*10)"
)

#: Numeric predictors with missing values (complete-case in the primary model).
MODEL_NUMERIC: list[str] = ["BMI", "Sleep_Hours", "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL", "Creatinine_mg_dL"]

UNIT_LABELS: dict[str, str] = {
    "I(Age / 10)": "Age (per 10 years)",
    "I(BMI / 5)": "BMI (per 5 kg/m²)",
    "Sleep_Hours": "Sleep (per extra hour)",
    "I(Fasting_Glucose_mg_dL / 10)": "Fasting glucose (per 10 mg/dL ≈ 0.56 mmol/L)",
    "I(Cholesterol_mg_dL / 20)": "Total cholesterol (per 20 mg/dL ≈ 0.52 mmol/L)",
    "I(Creatinine_mg_dL * 10)": "Creatinine (per 0.1 mg/dL ≈ 8.8 µmol/L)",
    "I(Waist_Circumference_cm / 10)": "Waist circumference (per 10 cm)",
}

VARIABLE_LABELS: dict[str, str] = {
    "Gender": "Gender", "Salt_Intake": "Salt", "Physical_Activity": "Activity",
    "Smoking_Status": "Smoking", "Alcohol_Consumption": "Alcohol", "Stress_Level": "Stress",
    "Family_History_HTN": "Family history",
}

REFERENCE_LEVELS: dict[str, str] = {
    "Gender": "Female", "Salt": "Normal", "Activity": "Moderate", "Smoking": "Never",
    "Alcohol": "Occasional", "Stress": "Low", "Family history": "No",
}


def readable_term(term: str) -> str:
    """Turn a patsy term such as ``C(Salt_Intake, Treatment('Normal'))[T.High]`` into ``Salt: High vs Normal``."""
    if term in UNIT_LABELS:
        return UNIT_LABELS[term]
    match = re.match(r"C\((\w+)(?:,.*)?\)\[T\.(.+)\]", term)
    if match:
        variable = VARIABLE_LABELS.get(match.group(1), match.group(1))
        return f"{variable}: {match.group(2)} vs {REFERENCE_LEVELS.get(variable, 'reference')}"
    return term


def model_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows usable for the model: salt and stress must be recorded (alcohol 'Not recorded' is kept as a level)."""
    keep = (frame["Salt_Intake"].astype(str) != NOT_RECORDED) & (frame["Stress_Level"].astype(str) != NOT_RECORDED)
    return frame[keep]


def fit_main_model(frame: pd.DataFrame, formula: str = MAIN_MODEL_FORMULA) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit the explanatory model and add readable labels."""
    table, info = logistic_odds_ratios(model_dataset(frame), formula)
    table.insert(0, "label", table["term"].map(readable_term))
    return table, info
