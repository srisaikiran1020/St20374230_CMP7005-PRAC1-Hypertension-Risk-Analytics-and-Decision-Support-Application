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

# --------------------------------------------------------------------------- clinical bands
# Age: 40 = NHS Health Check eligibility; 80 = NICE NG136 age split for BP targets.
AGE_BINS: list[float] = [18, 40, 60, 80, 120]
AGE_LABELS: list[str] = ["18-39", "40-59", "60-79", "80+"]

# BMI: WHO adult classification (kg/m2).
BMI_BINS: list[float] = [0, 18.5, 25, 30, 35, 40, 100]
BMI_LABELS: list[str] = [
    "Underweight (<18.5)", "Healthy (18.5-24.9)", "Overweight (25-29.9)",
    "Obesity I (30-34.9)", "Obesity II (35-39.9)", "Obesity III (40+)",
]

# Waist circumference, sex-specific (WHO 2011): (increased, substantially increased) in cm.
WAIST_THRESHOLDS: dict[str, tuple[float, float]] = {"Male": (94.0, 102.0), "Female": (80.0, 88.0)}
WAIST_LABELS: list[str] = ["Low", "Increased", "Substantially increased"]

# Fasting plasma glucose (mg/dL): ADA categories (100 and 126 mg/dL = 5.6 and 7.0 mmol/L).
GLUCOSE_BINS: list[float] = [0, 100, 126, 1000]
GLUCOSE_LABELS: list[str] = ["Normal (<100)", "Impaired fasting (100-125)", "Diabetic range (126+)"]

# Sleep duration (hours): 7-9 h recommended for adults (Hirshkowitz et al., 2015).
SLEEP_BINS: list[float] = [0, 6, 7, 9.0001, 24]
SLEEP_LABELS: list[str] = ["<6 h", "6-6.9 h", "7-9 h", ">9 h"]

# Blood pressure thresholds.
ACC_AHA_STAGE1 = (130, 80)  # dataset definition (Whelton et al., 2018)
NICE_CLINIC = (140, 90)  # UK clinic threshold (NICE NG136)

# Unit conversions to UK reporting units.
GLUCOSE_MG_DL_PER_MMOL_L: float = 18.016  # molar mass 180.16 g/mol
CHOLESTEROL_MG_DL_PER_MMOL_L: float = 38.67
CREATININE_UMOL_L_PER_MG_DL: float = 88.4

# --------------------------------------------------------------------------- reliability rules
MIN_RELIABLE_N: int = 30  # below this a cohort estimate is flagged as unreliable
MIN_CELL_N: int = 30  # minimum cell size shown in combination heatmaps
LIMITED_N: int = 100  # below this the CI is wide; shown as "limited precision"

# --------------------------------------------------------------------------- display
COLOURS: dict[str, str] = {
    "navy": "#1B2A41",
    "teal": "#0F766E",
    "teal_light": "#CCE7E4",
    "grey": "#6B7280",
    "grid": "#E5E7EB",
    "background": "#FAFAF7",
    "htn_yes": "#D55E00",  # Okabe-Ito vermillion
    "htn_no": "#0072B2",  # Okabe-Ito blue
    "female": "#CC79A7",  # Okabe-Ito reddish purple
    "male": "#009E73",  # Okabe-Ito bluish green
    "warning": "#B45309",
}
HTN_COLOURS: dict[str, str] = {"Yes": COLOURS["htn_yes"], "No": COLOURS["htn_no"]}
GENDER_COLOURS: dict[str, str] = {"Female": COLOURS["female"], "Male": COLOURS["male"]}

#: Human-readable labels (with units) used on every chart axis and table.
DISPLAY_NAMES: dict[str, str] = {
    "Age": "Age (years)",
    "Gender": "Gender",
    "BMI": "BMI (kg/m²)",
    "Waist_Circumference_cm": "Waist circumference (cm)",
    "Salt_Intake": "Salt intake",
    "Physical_Activity": "Physical activity",
    "Alcohol_Consumption": "Alcohol consumption",
    "Smoking_Status": "Smoking status",
    "Stress_Level": "Stress level",
    "Sleep_Hours": "Sleep (hours/night)",
    "Family_History_HTN": "Family history of hypertension",
    "Creatinine_mg_dL": "Creatinine (mg/dL)",
    "Fasting_Glucose_mg_dL": "Fasting glucose (mg/dL)",
    "Cholesterol_mg_dL": "Total cholesterol (mg/dL)",
    "Systolic_BP_mmHg": "Systolic BP (mmHg)",
    "Diastolic_BP_mmHg": "Diastolic BP (mmHg)",
    "BP_Category": "BP category (dataset)",
    "Hypertension": "Hypertension (dataset label)",
    "Age_Group": "Age group (years)",
    "BMI_Category": "BMI category",
    "Waist_Risk": "Waist circumference risk (sex-specific)",
    "Glucose_Category": "Fasting glucose category",
    "Sleep_Group": "Sleep duration",
    "Pulse_Pressure_mmHg": "Pulse pressure (mmHg)",
    "Mean_Arterial_Pressure_mmHg": "Mean arterial pressure (mmHg)",
    "Glucose_mmol_L": "Fasting glucose (mmol/L)",
    "Cholesterol_mmol_L": "Total cholesterol (mmol/L)",
    "Creatinine_umol_L": "Creatinine (µmol/L)",
}


def display_name(column: str) -> str:
    """Return the human-readable label (with units) for a column."""
    return DISPLAY_NAMES.get(column, column.replace("_", " "))
