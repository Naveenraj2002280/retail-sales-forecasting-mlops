"""
src/data_generation/generate_products.py
=========================================
Synthetic product catalogue generator.

Produces a realistic product master dataset with pricing, cost, stock
thresholds, and supply-chain attributes.  All domain values (categories,
price ranges, statuses, etc.) are driven by ``dataset_config.yaml``;
record counts come from ``config.yaml``.

Schema
------
product_id        – unique surrogate key (PRD-00001 … PRD-NNNNN)
product_name      – generated display name  (e.g. "Electronics Item 42")
category          – top-level category from config
subcategory       – child category within the parent category
supplier_id       – foreign key → suppliers.supplier_id (assigned later
                    by SupplierGenerator; placeholder NULL here to avoid
                    circular dependency – resolved in main script)
unit_price        – retail selling price
unit_cost         – purchase / manufacturing cost
reorder_point     – minimum stock level before reorder is triggered
max_stock         – warehouse capacity for this SKU
lead_time_days    – days from order to receipt
weight_kg         – shipping weight
is_perishable     – boolean flag
status            – Active | Discontinued | Seasonal
created_at        – record-creation timestamp
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.data_generation.base_generator import BaseGenerator
from src.common.yaml_loader import ConfigLoader
from configs.constants import Columns, DatasetName


class ProductGenerator(BaseGenerator):
    """
    Generates the synthetic product catalogue.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.
    """

    def __init__(self, config: ConfigLoader, dataset_config: ConfigLoader) -> None:
        super().__init__(config, dataset_config)
        self._num_products: int = self._config.get(
            "data_generation.num_products", default=200
        )
        self._output_filename: str = self._config.get(
            "output_files.products", default="products.csv"
        )

    # ------------------------------------------------------------------
    # generate
    # ------------------------------------------------------------------

    def generate(self) -> pd.DataFrame:
        """
        Generate the product dataset.

        Returns
        -------
        pd.DataFrame
            DataFrame with one row per product.
        """
        self._logger.info(
            "Generating %d product records …", self._num_products
        )

        # Domain values from dataset_config
        categories: List[str] = self._dataset_config.get_required(
            "products.categories"
        )
        subcategory_map: dict = self._dataset_config.get_required(
            "products.subcategory_map"
        )
        statuses: List[str] = self._dataset_config.get_required(
            "products.statuses"
        )
        active_ratio: float = self._dataset_config.get(
            "products.active_ratio", default=0.85
        )
        price_min: float = self._dataset_config.get(
            "products.price_range.min", default=1.99
        )
        price_max: float = self._dataset_config.get(
            "products.price_range.max", default=1999.99
        )
        margin_min: float = self._dataset_config.get(
            "products.cost_margin_range.min", default=0.20
        )
        margin_max: float = self._dataset_config.get(
            "products.cost_margin_range.max", default=0.60
        )
        reorder_min: int = self._dataset_config.get(
            "products.reorder_point_range.min", default=10
        )
        reorder_max: int = self._dataset_config.get(
            "products.reorder_point_range.max", default=200
        )
        max_stock_min: int = self._dataset_config.get(
            "products.max_stock_range.min", default=100
        )
        max_stock_max: int = self._dataset_config.get(
            "products.max_stock_range.max", default=2000
        )
        lead_min: int = self._dataset_config.get(
            "products.lead_time_days_range.min", default=1
        )
        lead_max: int = self._dataset_config.get(
            "products.lead_time_days_range.max", default=30
        )
        weight_min: float = self._dataset_config.get(
            "products.weight_kg_range.min", default=0.1
        )
        weight_max: float = self._dataset_config.get(
            "products.weight_kg_range.max", default=50.0
        )

        n = self._num_products

        # Primary keys
        product_ids = [f"PRD-{i:05d}" for i in range(1, n + 1)]

        # Categories and subcategories
        chosen_categories = self._rng.choice(categories, size=n)
        chosen_subcategories = np.array(
            [
                self._rng.choice(subcategory_map[cat])
                for cat in chosen_categories
            ]
        )

        # Pricing
        unit_prices = np.round(
            self._rng.uniform(price_min, price_max, size=n), 2
        )
        margins = self._rng.uniform(margin_min, margin_max, size=n)
        unit_costs = np.round(unit_prices * (1 - margins), 2)

        # Stock thresholds
        reorder_points = self._rng.integers(reorder_min, reorder_max + 1, size=n)
        max_stocks = self._rng.integers(max_stock_min, max_stock_max + 1, size=n)

        # Ensure reorder_point < max_stock
        reorder_points = np.minimum(reorder_points, max_stocks - 1)

        # Supply chain
        lead_times = self._rng.integers(lead_min, lead_max + 1, size=n)
        weights = np.round(self._rng.uniform(weight_min, weight_max, size=n), 2)
        is_perishable = self._rng.choice([True, False], size=n, p=[0.15, 0.85])

        # Status – weighted so active_ratio are Active
        non_active = [s for s in statuses if s != "Active"]
        inactive_weight = (1 - active_ratio) / len(non_active) if non_active else 0
        status_probs = [
            active_ratio if s == "Active" else inactive_weight
            for s in statuses
        ]
        chosen_statuses = self._rng.choice(statuses, size=n, p=np.array(status_probs, dtype=float))

        # Timestamps
        start_ts = pd.Timestamp("2018-01-01")
        end_ts = pd.Timestamp("2022-12-31")
        span_days = (end_ts - start_ts).days
        created_days = self._rng.integers(0, span_days, size=n)
        created_at = [start_ts + pd.Timedelta(days=int(d)) for d in created_days]

        self._df = pd.DataFrame(
            {
                Columns.PRODUCT_ID: product_ids,
                Columns.PRODUCT_NAME: [
                    f"{cat} Item {i}"
                    for i, cat in enumerate(chosen_categories, start=1)
                ],
                Columns.CATEGORY: chosen_categories,
                Columns.SUBCATEGORY: chosen_subcategories,
                Columns.UNIT_PRICE: unit_prices,
                Columns.UNIT_COST: unit_costs,
                Columns.REORDER_POINT: reorder_points,
                Columns.MAX_STOCK: max_stocks,
                Columns.LEAD_TIME_DAYS: lead_times,
                Columns.WEIGHT_KG: weights,
                Columns.IS_PERISHABLE: is_perishable,
                Columns.STATUS: chosen_statuses,
                Columns.CREATED_AT: created_at,
            }
        )

        self._logger.info(
            "Product generation complete: %d rows, %d columns.",
            len(self._df),
            len(self._df.columns),
        )
        return self._df

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self) -> bool:
        """
        Run data-quality checks on the generated product dataset.

        Checks
        ------
        * No duplicate product_id values
        * No nulls in critical columns
        * unit_price > 0
        * unit_cost > 0
        * unit_cost < unit_price  (cost is always less than retail price)
        * reorder_point < max_stock

        Returns
        -------
        bool
            ``True`` if all checks pass.
        """
        self._assert_generated()
        assert self._df is not None
        self._logger.info("Validating product dataset …")
        passed = True

        passed &= self._check_no_duplicates(Columns.PRODUCT_ID)
        passed &= self._check_no_nulls(
            [
                Columns.PRODUCT_ID,
                Columns.PRODUCT_NAME,
                Columns.CATEGORY,
                Columns.UNIT_PRICE,
                Columns.UNIT_COST,
                Columns.STATUS,
            ]
        )
        passed &= self._check_positive_values(Columns.UNIT_PRICE)
        passed &= self._check_positive_values(Columns.UNIT_COST)

        # unit_cost must be less than unit_price
        invalid_margin = (self._df[Columns.UNIT_COST] >= self._df[Columns.UNIT_PRICE]).sum()
        if invalid_margin > 0:
            self._logger.error(
                "unit_cost >= unit_price for %d row(s).", invalid_margin
            )
            passed = False

        # reorder_point must be less than max_stock
        invalid_stock = (
            self._df[Columns.REORDER_POINT] >= self._df[Columns.MAX_STOCK]
        ).sum()
        if invalid_stock > 0:
            self._logger.error(
                "reorder_point >= max_stock for %d row(s).", invalid_stock
            )
            passed = False

        if passed:
            self._logger.info("Product validation passed. ✓")
        else:
            self._logger.warning("Product validation completed with issues.")
        return passed

    # ------------------------------------------------------------------
    # save
    # ------------------------------------------------------------------

    def save(self) -> Path:
        """
        Save the product dataset to ``data/raw/products.csv``.

        Returns
        -------
        Path
            Absolute path of the saved file.
        """
        self._assert_generated()
        self._logger.info("Saving products dataset → %s", self._output_filename)
        path = self._save_to_csv(self._output_filename)
        self._logger.info("Products dataset saved: %s", path)
        return path
