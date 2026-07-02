"""
src/data_generation/generate_inventory.py
==========================================
Synthetic inventory snapshot generator.

Produces daily inventory-level snapshots for a sampled combination of
(product, store) pairs.  Each row represents the inventory state of a
specific product at a specific store on a given snapshot date.

Dependencies
------------
``InventoryGenerator`` requires:
    * ProductGenerator → for valid product_id values
    * StoreGenerator   → for valid store_id values

Pass these DataFrames via ``set_reference_data()`` *before* calling
``generate()``.

Schema
------
inventory_id        – unique surrogate key  (INV-000001 …)
product_id          – FK → products.product_id
store_id            – FK → stores.store_id
snapshot_date       – date of this inventory snapshot
quantity_on_hand    – total units physically in stock
quantity_reserved   – units allocated to pending orders
quantity_available  – quantity_on_hand - quantity_reserved  (>= 0)
last_restock_date   – most recent restock date for this (product, store)
reorder_triggered   – boolean; True when stock is at/below reorder_point
location            – warehouse zone / aisle
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.data_generation.base_generator import BaseGenerator
from src.common.yaml_loader import ConfigLoader
from configs.constants import Columns


class InventoryGenerator(BaseGenerator):
    """
    Generates the synthetic inventory snapshot dataset.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.
    """

    def __init__(self, config: ConfigLoader, dataset_config: ConfigLoader) -> None:
        super().__init__(config, dataset_config)
        self._num_inventory: int = self._config.get(
            "data_generation.num_inventory", default=50_000
        )
        self._output_filename: str = self._config.get(
            "output_files.inventory", default="inventory.csv"
        )
        self._start_date: str = self._config.get(
            "date_range.start_date", default="2022-01-01"
        )
        self._end_date: str = self._config.get(
            "date_range.end_date", default="2024-12-31"
        )

        self._products_df: Optional[pd.DataFrame] = None
        self._stores_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Reference data injection
    # ------------------------------------------------------------------

    def set_reference_data(
        self,
        products_df: pd.DataFrame,
        stores_df: pd.DataFrame,
    ) -> None:
        """
        Provide pre-generated reference DataFrames for FK sampling.

        Parameters
        ----------
        products_df : pd.DataFrame
            Must contain product_id and reorder_point columns.
        stores_df : pd.DataFrame
            Must contain store_id.
        """
        self._products_df = products_df
        self._stores_df = stores_df
        self._logger.debug("Reference data injected into InventoryGenerator.")

    # ------------------------------------------------------------------
    # generate
    # ------------------------------------------------------------------

    def generate(self) -> pd.DataFrame:
        """
        Generate the inventory snapshot dataset.

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        RuntimeError
            If reference data has not been set.
        """
        if self._products_df is None or self._stores_df is None:
            raise RuntimeError(
                "InventoryGenerator: call set_reference_data() before generate()."
            )

        self._logger.info(
            "Generating %d inventory snapshot records …", self._num_inventory
        )

        qty_min: int = self._dataset_config.get(
            "inventory.quantity_on_hand_range.min", default=0
        )
        qty_max: int = self._dataset_config.get(
            "inventory.quantity_on_hand_range.max", default=5000
        )
        res_min: int = self._dataset_config.get(
            "inventory.quantity_reserved_range.min", default=0
        )
        res_max: int = self._dataset_config.get(
            "inventory.quantity_reserved_range.max", default=500
        )
        reorder_ratio: float = self._dataset_config.get(
            "inventory.reorder_triggered_ratio", default=0.15
        )
        locations: list = self._dataset_config.get_required("inventory.locations")

        start = pd.Timestamp(self._start_date)
        end = pd.Timestamp(self._end_date)
        span_days = (end - start).days

        n = self._num_inventory

        # FK sampling
        product_ids: np.ndarray = self._rng.choice(
            self._products_df[Columns.PRODUCT_ID].values, size=n
        )
        store_ids: np.ndarray = self._rng.choice(
            self._stores_df[Columns.STORE_ID].values, size=n
        )

        # Reorder point lookup
        reorder_lookup: dict = dict(
            zip(
                self._products_df[Columns.PRODUCT_ID],
                self._products_df[Columns.REORDER_POINT],
            )
        )
        reorder_points = np.array([reorder_lookup[pid] for pid in product_ids])

        # Snapshot date
        snap_days = self._rng.integers(0, span_days + 1, size=n)
        snapshot_dates = [start + pd.Timedelta(days=int(d)) for d in snap_days]

        # Quantities
        qty_on_hand = self._rng.integers(qty_min, qty_max + 1, size=n)
        qty_reserved = self._rng.integers(res_min, res_max + 1, size=n)
        # reserved cannot exceed on-hand
        qty_reserved = np.minimum(qty_reserved, qty_on_hand)
        qty_available = qty_on_hand - qty_reserved

        # Reorder triggered: True when qty_on_hand <= reorder_point, or forced
        # by the configured ratio
        naturally_triggered = qty_on_hand <= reorder_points
        random_trigger = self._rng.random(n) < reorder_ratio
        reorder_triggered = naturally_triggered | random_trigger

        # Last restock date: random day before snapshot date
        last_restock = [
            snap - pd.Timedelta(days=int(self._rng.integers(1, 90)))
            for snap in snapshot_dates
        ]

        chosen_locations = self._rng.choice(locations, size=n)

        self._df = pd.DataFrame(
            {
                Columns.INVENTORY_ID: [
                    f"INV-{i:07d}" for i in range(1, n + 1)
                ],
                Columns.PRODUCT_ID: product_ids,
                Columns.STORE_ID: store_ids,
                Columns.SNAPSHOT_DATE: snapshot_dates,
                Columns.QUANTITY_ON_HAND: qty_on_hand,
                Columns.QUANTITY_RESERVED: qty_reserved,
                Columns.QUANTITY_AVAILABLE: qty_available,
                Columns.LAST_RESTOCK_DATE: last_restock,
                Columns.REORDER_TRIGGERED: reorder_triggered,
                Columns.LOCATION: chosen_locations,
            }
        )

        self._logger.info(
            "Inventory generation complete: %d rows, %d columns.",
            len(self._df),
            len(self._df.columns),
        )
        return self._df

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self) -> bool:
        """
        Validate the inventory dataset.

        Checks
        ------
        * No duplicate inventory_id
        * No nulls in key columns
        * quantity_on_hand >= 0
        * quantity_reserved >= 0
        * quantity_available >= 0
        * quantity_available == quantity_on_hand - quantity_reserved
        * FK validity for product_id and store_id

        Returns
        -------
        bool
        """
        self._assert_generated()
        assert self._df is not None
        self._logger.info("Validating inventory dataset …")
        passed = True

        passed &= self._check_no_duplicates(Columns.INVENTORY_ID)
        passed &= self._check_no_nulls(
            [
                Columns.INVENTORY_ID,
                Columns.PRODUCT_ID,
                Columns.STORE_ID,
                Columns.SNAPSHOT_DATE,
                Columns.QUANTITY_ON_HAND,
            ]
        )
        passed &= self._check_non_negative_values(Columns.QUANTITY_ON_HAND)
        passed &= self._check_non_negative_values(Columns.QUANTITY_RESERVED)
        passed &= self._check_non_negative_values(Columns.QUANTITY_AVAILABLE)

        # quantity_available == quantity_on_hand - quantity_reserved
        computed = (
            self._df[Columns.QUANTITY_ON_HAND] - self._df[Columns.QUANTITY_RESERVED]
        )
        mismatch = (self._df[Columns.QUANTITY_AVAILABLE] != computed).sum()
        if mismatch > 0:
            self._logger.error(
                "quantity_available mismatch in %d row(s).", mismatch
            )
            passed = False

        if self._products_df is not None:
            passed &= self._check_foreign_key(
                Columns.PRODUCT_ID, self._products_df[Columns.PRODUCT_ID]
            )
        if self._stores_df is not None:
            passed &= self._check_foreign_key(
                Columns.STORE_ID, self._stores_df[Columns.STORE_ID]
            )

        if passed:
            self._logger.info("Inventory validation passed. ✓")
        else:
            self._logger.warning("Inventory validation completed with issues.")
        return passed

    # ------------------------------------------------------------------
    # save
    # ------------------------------------------------------------------

    def save(self) -> Path:
        """Save inventory dataset to ``data/raw/inventory.csv``."""
        self._assert_generated()
        self._logger.info("Saving inventory dataset → %s", self._output_filename)
        path = self._save_to_csv(self._output_filename)
        self._logger.info("Inventory dataset saved: %s", path)
        return path
