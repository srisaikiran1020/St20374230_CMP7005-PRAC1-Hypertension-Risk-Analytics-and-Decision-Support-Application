"""Loading the supplied dataset without altering it."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_PATH


def file_sha256(path: Path | str) -> str:
    """Return the upper-case SHA-256 hex digest of a file (used to prove the raw file is unchanged)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_raw_data(path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV exactly as supplied.

    Only genuinely empty cells are treated as missing. pandas' default list of NA
    tokens (e.g. "None", "NA") is switched off on purpose: in a lifestyle dataset a
    literal "None" could be a meaningful answer and must not silently become missing.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        ValueError: if the file is empty.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frame = pd.read_csv(path, keep_default_na=False, na_values=[""])
    if frame.empty:
        raise ValueError(f"Dataset is empty: {path}")
    return frame
