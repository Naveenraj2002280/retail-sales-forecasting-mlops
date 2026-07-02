"""
scripts/run_data_generation.py
================================
Main entry-point for the feature/data-generation branch.

Orchestrates the full synthetic dataset generation pipeline in the correct
dependency order:

    1. Products      – independent (no FK dependencies)
    2. Stores        – independent
    3. Customers     – independent
    4. Suppliers     – independent
    5. Holidays      – independent (date-driven only)
    6. Promotions    – independent
    7. Sales         – depends on Products, Stores, Customers
    8. Inventory     – depends on Products, Stores

After generation each dataset is validated then saved to ``data/raw/``.

Usage
-----
From the repository root::

    python scripts/run_data_generation.py

    # Override config location if needed:
    python scripts/run_data_generation.py \
        --config configs/config.yaml \
        --dataset-config configs/dataset_config.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict

# Ensure the project root is on sys.path so that ``src.*`` imports work when
# the script is executed from the repo root.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.common.logger import get_logger
from src.common.yaml_loader import load_config
from src.common.file_utils import ensure_directory

from src.data_generation.generate_products import ProductGenerator
from src.data_generation.generate_stores import StoreGenerator
from src.data_generation.generate_customers import CustomerGenerator
from src.data_generation.generate_suppliers import SupplierGenerator
from src.data_generation.generate_holidays import HolidayGenerator
from src.data_generation.generate_promotions import PromotionGenerator
from src.data_generation.generate_sales import SalesGenerator
from src.data_generation.generate_inventory import InventoryGenerator

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# CLI argument parsing
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate all synthetic retail datasets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the main project configuration file.",
    )
    parser.add_argument(
        "--dataset-config",
        type=str,
        default="configs/dataset_config.yaml",
        help="Path to the dataset-specific configuration file.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Pipeline step runner
# ---------------------------------------------------------------------------

def _run_step(generator, name: str) -> bool:
    """
    Execute generate → validate → save for a single generator.

    Parameters
    ----------
    generator : BaseGenerator
        Concrete generator instance.
    name : str
        Display name used in log messages.

    Returns
    -------
    bool
        ``True`` on full success, ``False`` if validation found issues
        (file is still saved – downstream teams can decide on tolerance).
    """
    logger.info("=" * 60)
    logger.info("STEP: %s", name)
    logger.info("=" * 60)

    t0 = time.perf_counter()

    # 1. Generate
    logger.info("[%s] Running generate() …", name)
    df = generator.generate()
    logger.info("[%s] Generated %d rows.", name, len(df))

    # 2. Validate
    logger.info("[%s] Running validate() …", name)
    valid = generator.validate()
    if not valid:
        logger.warning("[%s] Validation reported issues – proceeding to save.", name)

    # 3. Save
    logger.info("[%s] Running save() …", name)
    output_path = generator.save()
    logger.info("[%s] Saved → %s", name, output_path)

    elapsed = time.perf_counter() - t0
    logger.info("[%s] Completed in %.2f s.", name, elapsed)

    return valid


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    """Execute the full data generation pipeline."""
    args = _parse_args()

    logger.info("=" * 60)
    logger.info("Retail Sales Forecasting – Data Generation Pipeline")
    logger.info("=" * 60)

    # --- Load configuration ---
    logger.info("Loading configuration: %s", args.config)
    cfg = load_config(args.config)

    logger.info("Loading dataset configuration: %s", args.dataset_config)
    ds_cfg = load_config(args.dataset_config)

    # --- Ensure output directory exists ---
    raw_dir = cfg.get("paths.raw_data_dir", default="data/raw")
    ensure_directory(raw_dir)
    logger.info("Output directory ready: %s", raw_dir)

    pipeline_start = time.perf_counter()
    results: Dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Independent generators (no FK dependencies)
    # ------------------------------------------------------------------

    # 1. Products
    product_gen = ProductGenerator(cfg, ds_cfg)
    results["products"] = _run_step(product_gen, "ProductGenerator")
    products_df = product_gen.dataframe

    # 2. Stores
    store_gen = StoreGenerator(cfg, ds_cfg)
    results["stores"] = _run_step(store_gen, "StoreGenerator")
    stores_df = store_gen.dataframe

    # 3. Customers
    customer_gen = CustomerGenerator(cfg, ds_cfg)
    results["customers"] = _run_step(customer_gen, "CustomerGenerator")
    customers_df = customer_gen.dataframe

    # 4. Suppliers
    supplier_gen = SupplierGenerator(cfg, ds_cfg)
    results["suppliers"] = _run_step(supplier_gen, "SupplierGenerator")

    # 5. Holidays
    holiday_gen = HolidayGenerator(cfg, ds_cfg)
    results["holidays"] = _run_step(holiday_gen, "HolidayGenerator")

    # 6. Promotions
    promo_gen = PromotionGenerator(cfg, ds_cfg)
    results["promotions"] = _run_step(promo_gen, "PromotionGenerator")

    # ------------------------------------------------------------------
    # FK-dependent generators
    # ------------------------------------------------------------------

    # 7. Sales – depends on products, stores, customers
    sales_gen = SalesGenerator(cfg, ds_cfg)
    sales_gen.set_reference_data(
        products_df=products_df,
        stores_df=stores_df,
        customers_df=customers_df,
    )
    results["sales"] = _run_step(sales_gen, "SalesGenerator")

    # 8. Inventory – depends on products, stores
    inventory_gen = InventoryGenerator(cfg, ds_cfg)
    inventory_gen.set_reference_data(
        products_df=products_df,
        stores_df=stores_df,
    )
    results["inventory"] = _run_step(inventory_gen, "InventoryGenerator")

    # ------------------------------------------------------------------
    # Pipeline summary
    # ------------------------------------------------------------------
    total_elapsed = time.perf_counter() - pipeline_start
    logger.info("=" * 60)
    logger.info("DATA GENERATION PIPELINE SUMMARY")
    logger.info("=" * 60)
    all_passed = True
    for dataset, passed in results.items():
        status = "PASS ✓" if passed else "WARN ⚠"
        logger.info("  %-15s  %s", dataset, status)
        if not passed:
            all_passed = False
    logger.info("-" * 60)
    logger.info("Total pipeline time: %.2f seconds", total_elapsed)
    logger.info(
        "Overall result: %s",
        "ALL PASSED ✓" if all_passed else "COMPLETED WITH WARNINGS ⚠",
    )
    logger.info("=" * 60)

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
