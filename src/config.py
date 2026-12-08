"""Central configuration: paths, schema, category orders, clinical cut-offs and colours.

Everything that encodes an analytical decision lives here so that the notebook,
the app and the tests all use the same definitions.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- paths
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
RAW_DATA_PATH: Path = PROJECT_ROOT / "data" / "raw" / "hypertension_dataset_5000.csv"
PROCESSED_DATA_PATH: Path = PROJECT_ROOT / "data" / "processed" / "hypertension_processed.csv"
RAW_DATA_SHA256: str = "335CD4E8C634AA5C1B8F27E1A4266446188F7BCE537306E42F75A57890DD4AB8"

# --------------------------------------------------------------------------- schema
NUMERIC_COLUMNS: list[str] = [
    "Age",
    "BMI",
    "Waist_Circumference_cm",
    "Sleep_Hours",
    "Creatinine_mg_dL",
    "Fasting_Glucose_mg_dL",
    "Cholesterol_mg_dL",
    "Systolic_BP_mmHg",
    "Diastolic_BP_mmHg",
]

CATEGORY_ORDERS: dict[str, list[str]] = {
    "Gender": ["Female", "Male"],
    "Salt_Intake": ["Low", "Normal", "High", "Very High"],
    "Physical_Activity": ["Sedentary", "Light", "Moderate", "Active"],
    "Alcohol_Consumption": ["Occasional", "Moderate", "Heavy"],
    "Smoking_Status": ["Never", "Former", "Current"],
    "Stress_Level": ["Low", "Moderate", "High", "Very High"],
    "Family_History_HTN": ["No", "Yes"],
    "BP_Category": ["Normal", "Elevated", "Stage 1 Hypertension", "Stage 2 Hypertension"],
    "Hypertension": ["No", "Yes"],
}

EXPECTED_COLUMNS: list[str] = [
    "Age", "Gender", "BMI", "Waist_Circumference_cm", "Salt_Intake", "Physical_Activity",
    "Alcohol_Consumption", "Smoking_Status", "Stress_Level", "Sleep_Hours", "Family_History_HTN",
    "Creatinine_mg_dL", "Fasting_Glucose_mg_dL", "Cholesterol_mg_dL", "Systolic_BP_mmHg",
    "Diastolic_BP_mmHg", "BP_Category", "Hypertension",
]

#: Variables that define (or are derived from) the outcome and must never be used
#: as explanatory risk factors (circular reasoning).
OUTCOME_DEFINING: list[str] = [
    "Systolic_BP_mmHg", "Diastolic_BP_mmHg", "BP_Category", "Pulse_Pressure_mmHg",
    "Mean_Arterial_Pressure_mmHg", "NICE_Clinic_Threshold",
]

#: Label used for categorical values that were blank in the source file.
NOT_RECORDED: str = "Not recorded"
#: Categorical columns where blanks are kept as an explicit level (not imputed).
CATEGORICAL_WITH_MISSING: list[str] = ["Alcohol_Consumption", "Salt_Intake", "Stress_Level"]

# Broad physiological plausibility limits (adult). Values outside are *flagged*, not deleted.
PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "Age": (18, 110),
    "BMI": (12, 70),
    "Waist_Circumference_cm": (40, 200),
    "Sleep_Hours": (0, 16),
    "Creatinine_mg_dL": (0.2, 15),
    "Fasting_Glucose_mg_dL": (40, 600),
    "Cholesterol_mg_dL": (70, 500),
    "Systolic_BP_mmHg": (60, 260),
    "Diastolic_BP_mmHg": (30, 160),
}

