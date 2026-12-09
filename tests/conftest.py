"""Shared fixtures: a small, hand-checkable dataset that mirrors the real schema."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import EXPECTED_COLUMNS  # noqa: E402


def _row(age, gender, bmi, waist, salt, activity, alcohol, smoking, stress, sleep, family,
         creat, glucose, chol, sbp, dbp, category, htn):
    return dict(zip(EXPECTED_COLUMNS, [age, gender, bmi, waist, salt, activity, alcohol, smoking, stress,
                                       sleep, family, creat, glucose, chol, sbp, dbp, category, htn]))


@pytest.fixture
def raw_small() -> pd.DataFrame:
    """Eight records with known properties (two blanks in alcohol, one missing glucose)."""
    rows = [
        _row(25.0, "Female", 22.0, 75.0, "Low", "Active", "Occasional", "Never", "Low", 7.5, "No", 0.8, 85.0, 170.0, 110, 70, "Normal", "No"),
        _row(35.5, "Male", 25.0, 94.0, "Normal", "Moderate", np.nan, "Never", "Moderate", 6.5, "No", 0.9, 99.9, 180.0, 125, 75, "Elevated", "No"),
        _row(45.0, "Female", 29.9, 88.0, "High", "Light", "Moderate", "Former", "High", 5.5, "Yes", 1.0, 100.0, 200.0, 132, 78, "Stage 1 Hypertension", "Yes"),
        _row(55.0, "Male", 30.0, 101.9, "Very High", "Sedentary", "Heavy", "Current", "Very High", 9.0, "Yes", 1.2, 126.0, 220.0, 145, 85, "Stage 2 Hypertension", "Yes"),
        _row(65.0, "Female", 35.0, 79.9, "High", "Light", np.nan, "Former", "High", 9.5, "No", 1.1, np.nan, 210.0, 118, 82, "Stage 1 Hypertension", "Yes"),
        _row(75.0, "Male", 40.0, 102.0, "Normal", "Sedentary", "Occasional", "Never", "Low", 7.0, "Yes", 1.3, 110.0, 190.0, 128, 92, "Stage 2 Hypertension", "Yes"),
        _row(80.0, "Female", 18.4, 70.0, "Low", "Active", "Moderate", "Never", "Low", 8.0, "No", 0.7, 90.0, 160.0, 119, 79, "Normal", "No"),
        _row(39.9, "Male", 24.9, 85.0, "Normal", "Moderate", "Occasional", "Current", "Moderate", 6.0, "No", 0.85, 95.0, 175.0, 120, 79, "Elevated", "No"),
    ]
    return pd.DataFrame(rows, columns=EXPECTED_COLUMNS)


@pytest.fixture
def raw_csv(tmp_path: Path, raw_small: pd.DataFrame) -> Path:
    path = tmp_path / "small.csv"
    raw_small.to_csv(path, index=False)
    return path


@pytest.fixture
def processed_small(raw_small: pd.DataFrame) -> pd.DataFrame:
    from src.features import add_features
    from src.preprocessing import preprocess

    processed, _ = preprocess(raw_small)
    return add_features(processed)
