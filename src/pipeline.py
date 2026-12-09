"""One entry point that produces the analysis-ready dataset used everywhere."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import PROCESSED_DATA_PATH, RAW_DATA_PATH
from src.data_loader import load_raw_data
from src.features import add_features
from src.preprocessing import preprocess


def build_analysis_dataset(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV, preprocess it and add engineered features."""
    processed, _ = preprocess(load_raw_data(path))
    return add_features(processed)


def export_processed(frame: pd.DataFrame, path: Path | str = PROCESSED_DATA_PATH) -> Path:
    """Write the analysis-ready dataset to CSV (a convenience copy; it is always rebuilt from raw)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path
