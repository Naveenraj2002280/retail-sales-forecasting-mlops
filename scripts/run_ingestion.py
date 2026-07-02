"""
scripts/run_ingestion.py
==========================
Main entry-point for the data ingestion pipeline.

This script:
1. Resolves project paths and bootstraps logging.
2. Loads ``config.yaml`` and ``dataset_config.yaml``.
3. Instantiates ``IngestionManager`` and runs the full ingestion.
4. Exits with code 0 on success or 1 on failure.

Usage
-----
    # Run all datasets (order determined by config.yaml ingestion.datasets)
    python scripts/run_ingestion.py

    # Run specific datasets only
    python scripts/run_ingestion.py --datasets products stores

    # Custom config paths
    python scripts/run_ingestion.py \\
        --config configs/config.yaml \\
        --dataset-config configs/dataset_config.yaml

Prerequisites
-------------
    * Raw CSV files must exist under data/raw/
    * Run data generation first:  python scripts/run_data_generation.py
    * PySpark and Delta Lake must be installed:  pip install -r requirements.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path regardless of working directory
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.common.logger import get_logger, setup_logging
from src.common.yaml_loader import load_config
from src.data_ingestion.ingestion_manager import IngestionManager

setup_logging()
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retail Sales Forecasting – Data Ingestion Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default=str(_PROJECT_ROOT / "configs" / "config.yaml"),
        help="Path to config.yaml (default: configs/config.yaml)",
    )
    parser.add_argument(
        "--dataset-config",
        default=str(_PROJECT_ROOT / "configs" / "dataset_config.yaml"),
        help="Path to dataset_config.yaml",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        metavar="DATASET",
        help=(
            "Subset of datasets to ingest.  "
            "Example: --datasets products stores sales"
        ),
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    args = _parse_args()

    logger.info("=" * 70)
    logger.info("Retail Sales Forecasting – Data Ingestion Pipeline")
    logger.info("Config       : %s", args.config)
    logger.info("Dataset cfg  : %s", args.dataset_config)
    if args.datasets:
        logger.info("Datasets     : %s", ", ".join(args.datasets))
    else:
        logger.info("Datasets     : all (from config.yaml)")
    logger.info("=" * 70)

    # Verify raw data directory exists before starting Spark
    config = load_config(args.config)
    dataset_config = load_config(args.dataset_config)

    raw_dir = _PROJECT_ROOT / config.get("paths.raw_data_dir", default="data/raw")
    if not raw_dir.is_dir():
        logger.error(
            "Raw data directory not found: %s\n"
            "Run the data generation script first:\n"
            "    python scripts/run_data_generation.py",
            raw_dir,
        )
        return 1

    csv_files = list(raw_dir.glob("*.csv"))
    if not csv_files:
        logger.error(
            "No CSV files found in %s.\n"
            "Run the data generation script first:\n"
            "    python scripts/run_data_generation.py",
            raw_dir,
        )
        return 1

    logger.info("Found %d CSV file(s) in %s.", len(csv_files), raw_dir)

    # Run ingestion
    manager = IngestionManager(config, dataset_config)
    success = manager.run(datasets=args.datasets)

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
