"""Tests for loading, validation, preprocessing and feature engineering."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.config import NOT_RECORDED, RAW_DATA_PATH, RAW_DATA_SHA256
from src.data_loader import file_sha256, load_raw_data
from src.features import add_features, mean_arterial_pressure, pulse_pressure, waist_risk
from src.preprocessing import complete_case_counts, missingness_table, preprocess, preprocessing_audit
from src.validation import (
    audit_label_derivation, check_bp_pairs, check_categories, check_ranges, check_schema,
    count_exact_duplicates, derive_acc_aha_category,
)


# ---------------------------------------------------------------- loading
def test_load_raw_data_reads_blanks_as_missing(raw_csv):
    frame = load_raw_data(raw_csv)
    assert frame.shape == (8, 18)
    assert frame["Alcohol_Consumption"].isna().sum() == 2
    assert frame["Fasting_Glucose_mg_dL"].isna().sum() == 1


def test_load_raw_data_keeps_literal_none_text(tmp_path, raw_small):
    raw_small.loc[0, "Alcohol_Consumption"] = "None"
    path = tmp_path / "none.csv"
    raw_small.to_csv(path, index=False)
    assert load_raw_data(path).loc[0, "Alcohol_Consumption"] == "None"


def test_load_raw_data_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_data(tmp_path / "does_not_exist.csv")


def test_load_raw_data_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("Age,Gender\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_raw_data(path)


@pytest.mark.skipif(not RAW_DATA_PATH.exists(), reason="supplied dataset not present")
def test_supplied_dataset_is_unmodified():
    assert file_sha256(RAW_DATA_PATH) == RAW_DATA_SHA256


# ---------------------------------------------------------------- validation
def test_schema_detects_missing_and_extra_columns(raw_small):
    report = check_schema(raw_small.drop(columns=["BMI"]).assign(Extra=1))
    assert report == {"missing_columns": ["BMI"], "unexpected_columns": ["Extra"]}


def test_category_check_flags_case_and_whitespace_variants(raw_small):
    raw_small.loc[0, "Gender"] = "female "
    assert check_categories(raw_small) == {"Gender": ["female "]}


def test_range_check_flags_implausible_values(raw_small):
    raw_small.loc[0, "BMI"] = 5
    table = check_ranges(raw_small).set_index("variable")
    assert table.loc["BMI", "below_range"] == 1
    assert table.loc["Age", "below_range"] == 0


def test_duplicate_and_bp_pair_checks(raw_small):
    doubled = pd.concat([raw_small, raw_small.iloc[[0]]], ignore_index=True)
    assert count_exact_duplicates(doubled) == 1
    doubled.loc[0, "Diastolic_BP_mmHg"] = 120
    assert check_bp_pairs(doubled) == 1


@pytest.mark.parametrize("sbp,dbp,expected", [
    (119, 79, "Normal"), (120, 79, "Elevated"), (129, 79, "Elevated"), (130, 70, "Stage 1 Hypertension"),
    (118, 80, "Stage 1 Hypertension"), (139, 89, "Stage 1 Hypertension"), (140, 60, "Stage 2 Hypertension"),
    (110, 90, "Stage 2 Hypertension"),
])
def test_acc_aha_boundaries(sbp, dbp, expected):
    assert derive_acc_aha_category(pd.Series([sbp]), pd.Series([dbp])).iloc[0] == expected


def test_label_audit_on_consistent_fixture(raw_small):
    audit = audit_label_derivation(raw_small)
    assert audit["category_mismatches"] == 0
    assert audit["label_mismatches"] == 0


# ---------------------------------------------------------------- preprocessing
def test_preprocess_keeps_rows_and_marks_not_recorded(raw_small):
    processed, log = preprocess(raw_small)
    assert log == {"rows_in": 8, "duplicates_removed": 0, "rows_out": 8}
    assert (processed["Alcohol_Consumption"] == NOT_RECORDED).sum() == 2
    assert processed["Fasting_Glucose_mg_dL"].isna().sum() == 1  # numeric not imputed
    assert processed["HTN"].tolist() == [0, 0, 1, 1, 1, 1, 0, 0]
    assert processed["Salt_Intake"].cat.ordered


def test_preprocess_removes_exact_duplicates(raw_small):
    processed, log = preprocess(pd.concat([raw_small, raw_small.iloc[[2]]], ignore_index=True))
    assert log["duplicates_removed"] == 1
    assert len(processed) == 8


def test_preprocess_does_not_mutate_input(raw_small):
    before = raw_small.copy()
    preprocess(raw_small)
    pd.testing.assert_frame_equal(raw_small, before)


def test_missingness_and_complete_cases(processed_small):
    table = missingness_table(processed_small).set_index("variable")
    assert table.loc["Alcohol_Consumption", "missing"] == 2
    assert table.loc["Alcohol_Consumption", "missing_pct"] == 25.0
    assert complete_case_counts(processed_small, ["Alcohol_Consumption", "Fasting_Glucose_mg_dL"]) == 6


def test_preprocessing_audit_reports_no_row_loss(raw_small):
    processed, _ = preprocess(raw_small)
    audit = preprocessing_audit(raw_small, processed).set_index("measure")
    assert audit.loc["Rows", "before"] == audit.loc["Rows", "after"] == 8
    assert audit.loc["Hypertension prevalence (%)", "after"] == 50.0


# ---------------------------------------------------------------- features
def test_band_boundaries_are_left_closed(processed_small):
    f = processed_small
    assert f.loc[1, "BMI_Category"] == "Overweight (25-29.9)"  # 25.0
    assert f.loc[7, "BMI_Category"] == "Healthy (18.5-24.9)"  # 24.9
    assert f.loc[6, "BMI_Category"] == "Underweight (<18.5)"  # 18.4
    assert f.loc[5, "BMI_Category"] == "Obesity III (40+)"  # 40.0
    assert f.loc[7, "Age_Group"] == "18-39"  # 39.9
    assert f.loc[6, "Age_Group"] == "80+"  # 80.0
    assert f.loc[2, "Glucose_Category"] == "Impaired fasting (100-125)"  # 100.0
    assert f.loc[3, "Glucose_Category"] == "Diabetic range (126+)"  # 126.0
    assert pd.isna(f.loc[4, "Glucose_Category"])  # missing stays missing
    assert f.loc[3, "Sleep_Group"] == "7-9 h"  # 9.0
    assert f.loc[4, "Sleep_Group"] == ">9 h"  # 9.5
    assert f.loc[7, "Sleep_Group"] == "6-6.9 h"  # 6.0


def test_waist_risk_is_sex_specific():
    waist = pd.Series([79.9, 80.0, 88.0, 93.9, 94.0, 102.0, np.nan])
    gender = pd.Series(["Female", "Female", "Female", "Male", "Male", "Male", "Male"])
    result = list(waist_risk(waist, gender))
    assert result[:6] == ["Low", "Increased", "Substantially increased", "Low", "Increased", "Substantially increased"]
    assert pd.isna(result[6])


def test_bp_derived_features():
    sbp, dbp = pd.Series([120, 150]), pd.Series([80, 90])
    assert pulse_pressure(sbp, dbp).tolist() == [40, 60]
    assert mean_arterial_pressure(sbp, dbp).round(2).tolist() == [93.33, 110.0]


def test_add_features_unit_conversions_and_nice_flag(processed_small):
    f = processed_small
    assert math.isclose(f.loc[0, "Glucose_mmol_L"], round(85.0 / 18.016, 2))
    assert math.isclose(f.loc[0, "Creatinine_umol_L"], round(0.8 * 88.4, 1))
    assert f["NICE_Clinic_Threshold"].tolist() == [False, False, False, True, False, True, False, False]


def test_add_features_does_not_scale_original_columns(processed_small, raw_small):
    pd.testing.assert_series_equal(processed_small["BMI"], raw_small["BMI"], check_names=False)
