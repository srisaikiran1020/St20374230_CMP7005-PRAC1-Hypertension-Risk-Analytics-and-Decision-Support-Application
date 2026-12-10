"""Cohort filtering/comparison edge cases and the missing-data sensitivity helpers."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.cohorts import CohortFilter, apply_filter, cohort_summary, compare_cohorts, reliability, two_way_prevalence
from src.config import NOT_RECORDED
from src.sensitivity import alcohol_scenario_frame, group_median_impute


def test_filter_by_age_and_category(processed_small):
    cohort = CohortFilter(age_range=(40, 70), categories={"Gender": ["Female"]})
    result = apply_filter(processed_small, cohort)
    assert result["Age"].tolist() == [45.0, 65.0]
    assert "female" in cohort.describe().lower()


def test_empty_filter_returns_everything(processed_small):
    assert len(apply_filter(processed_small, CohortFilter())) == 8
    assert CohortFilter().describe() == "whole population"


def test_unknown_filter_column_raises(processed_small):
    with pytest.raises(KeyError):
        apply_filter(processed_small, CohortFilter(categories={"Nonexistent": ["x"]}))


def test_empty_cohort_summary_is_safe(processed_small):
    empty = apply_filter(processed_small, CohortFilter(age_range=(100, 110)))
    summary = cohort_summary(empty)
    assert summary["n"] == 0 and summary["reliability"] == "empty"
    assert math.isnan(summary["prevalence_pct"])


def test_single_category_cohort(processed_small):
    males = apply_filter(processed_small, CohortFilter(categories={"Gender": ["Male"]}))
    summary = cohort_summary(males)
    assert summary["n"] == 4 and summary["female_pct"] == 0.0
    assert summary["prevalence_pct"] == 50.0


@pytest.mark.parametrize("n,label", [(0, "empty"), (29, "insufficient"), (30, "limited"), (99, "limited"), (100, "adequate")])
def test_reliability_thresholds(n, label):
    assert reliability(n) == label


def test_compare_cohorts_reports_overlap(processed_small):
    a = apply_filter(processed_small, CohortFilter(age_range=(18, 60)))
    b = apply_filter(processed_small, CohortFilter(categories={"Gender": ["Male"]}))
    result = compare_cohorts(a, b)
    assert result["overlapping"] and result["overlap"] == 3
    same = compare_cohorts(a, a)
    assert same["identical"] and same["difference_pp"] == 0


def test_compare_with_empty_cohort_returns_nan(processed_small):
    empty = processed_small.iloc[0:0]
    assert math.isnan(compare_cohorts(processed_small, empty)["difference_pp"])


def test_two_way_prevalence_suppresses_small_cells(processed_small):
    table = two_way_prevalence(processed_small, "Gender", "Physical_Activity", min_n=2)
    assert table["n"].sum() == 8
    assert table.loc[table["n"] < 2, "suppressed"].all()


def test_alcohol_scenarios(processed_small):
    cc = alcohol_scenario_frame(processed_small, "B. Complete-case")
    assert len(cc) == 6 and NOT_RECORDED not in cc["Alcohol_Consumption"].cat.categories
    low = alcohol_scenario_frame(processed_small, "C. Blank = lowest observed level")
    assert (low["Alcohol_Consumption"] == "Occasional").sum() == 5
    heavy = alcohol_scenario_frame(processed_small, "D. Blank = Heavy (worst case)")
    assert (heavy["Alcohol_Consumption"] == "Heavy").sum() == 3
    primary = alcohol_scenario_frame(processed_small, "A. Not recorded kept as own group (primary)")
    assert (primary["Alcohol_Consumption"] == NOT_RECORDED).sum() == 2


def test_group_median_impute_fills_within_group():
    frame = pd.DataFrame({"g": ["a", "a", "a", "b", "b"], "v": [1.0, 3.0, np.nan, 10.0, np.nan]})
    result = group_median_impute(frame, ["v"], ["g"])
    assert result["v"].tolist() == [1.0, 3.0, 2.0, 10.0, 10.0]
    assert frame["v"].isna().sum() == 2  # input untouched
