

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PROCESSED_DATA_PATH, RAW_DATA_PATH  # noqa: E402
from src.pipeline import build_analysis_dataset, export_processed  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export the analysis-ready HyperScope dataset to CSV.")
    parser.add_argument("--input", type=Path, default=RAW_DATA_PATH, help="raw CSV file (default: %(default)s)")
    parser.add_argument("--output", type=Path, default=PROCESSED_DATA_PATH, help="where to save (default: %(default)s)")
    args = parser.parse_args(argv)

    data = build_analysis_dataset(args.input)
    path = export_processed(data, args.output)
    print(f"Saved {len(data):,} rows and {data.shape[1]} columns to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
