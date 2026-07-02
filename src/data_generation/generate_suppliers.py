"""
src/data_generation/generate_suppliers.py
==========================================
Synthetic supplier master generator.

Produces a supplier dataset used to model procurement and replenishment
relationships.  Products are linked to suppliers via supplier_id.

Schema
------
supplier_id     – unique surrogate key  (SUP-00001 … SUP-NNNNN)
supplier_name   – generated placeholder name
contact_name    – supplier account manager placeholder
contact_email   – placeholder contact e-mail
category        – product category this supplier primarily serves
payment_terms   – Net 30 | Net 60 | Net 90 | COD
rating          – supplier quality/reliability rating  (1.0 – 5.0)
lead_time_days  – typical lead time for orders
status          – Active | Inactive | Suspended
created_at      – record-creation timestamp
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.data_generation.base_generator import BaseGenerator
from src.common.yaml_loader import ConfigLoader
from configs.constants import Columns


class SupplierGenerator(BaseGenerator):
    """
    Generates the synthetic supplier master dataset.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.
    """

    def __init__(self, config: ConfigLoader, dataset_config: ConfigLoader) -> None:
        super().__init__(config, dataset_config)
        self._num_suppliers: int = self._config.get(
            "data_generation.num_suppliers", default=30
        )
        self._output_filename: str = self._config.get(
            "output_files.suppliers", default="suppliers.csv"
        )

    # ------------------------------------------------------------------
    # generate
    # ------------------------------------------------------------------

    def generate(self) -> pd.DataFrame:
        """
        Generate the supplier dataset.

        Returns
        -------
        pd.DataFrame
        """
        self._logger.info(
            "Generating %d supplier records …", self._num_suppliers
        )

        categories: List[str] = self._dataset_config.get_required(
            "suppliers.categories"
        )
        payment_terms: List[str] = self._dataset_config.get_required(
            "suppliers.payment_terms"
        )
        statuses: List[str] = self._dataset_config.get_required("suppliers.statuses")
        active_ratio: float = self._dataset_config.get(
            "suppliers.active_ratio", default=0.90
        )
        rating_min: float = self._dataset_config.get(
            "suppliers.rating_range.min", default=1.0
        )
        rating_max: float = self._dataset_config.get(
            "suppliers.rating_range.max", default=5.0
        )
        lead_min: int = self._dataset_config.get(
            "suppliers.lead_time_days_range.min", default=1
        )
        lead_max: int = self._dataset_config.get(
            "suppliers.lead_time_days_range.max", default=60
        )

        n = self._num_suppliers

        supplier_ids = [f"SUP-{i:05d}" for i in range(1, n + 1)]
        supplier_names = [f"Supplier Co. {i:03d}" for i in range(1, n + 1)]
        contact_names = [f"Contact Person {i:03d}" for i in range(1, n + 1)]
        contact_emails = [f"contact{i:05d}@supplier.com" for i in range(1, n + 1)]

        chosen_categories = self._rng.choice(categories, size=n)
        chosen_terms = self._rng.choice(payment_terms, size=n)
        ratings = np.round(self._rng.uniform(rating_min, rating_max, size=n), 1)
        lead_times = self._rng.integers(lead_min, lead_max + 1, size=n)

        non_active = [s for s in statuses if s != "Active"]
        inactive_wt = (1 - active_ratio) / len(non_active) if non_active else 0
        status_probs = [
            active_ratio if s == "Active" else inactive_wt for s in statuses
        ]
        chosen_statuses = self._rng.choice(statuses, size=n, p=np.array(status_probs, dtype=float))

        start_ts = pd.Timestamp("2015-01-01")
        end_ts = pd.Timestamp("2021-12-31")
        span_days = (end_ts - start_ts).days
        created_days = self._rng.integers(0, span_days, size=n)
        created_at = [start_ts + pd.Timedelta(days=int(d)) for d in created_days]

        self._df = pd.DataFrame(
            {
                Columns.SUPPLIER_ID: supplier_ids,
                Columns.SUPPLIER_NAME: supplier_names,
                Columns.CONTACT_NAME: contact_names,
                Columns.CONTACT_EMAIL: contact_emails,
                Columns.CATEGORY: chosen_categories,
                Columns.PAYMENT_TERMS: chosen_terms,
                Columns.RATING: ratings,
                Columns.LEAD_TIME_DAYS: lead_times,
                Columns.STATUS: chosen_statuses,
                Columns.CREATED_AT: created_at,
            }
        )

        self._logger.info(
            "Supplier generation complete: %d rows, %d columns.",
            len(self._df),
            len(self._df.columns),
        )
        return self._df

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self) -> bool:
        """
        Validate the supplier dataset.

        Checks
        ------
        * No duplicate supplier_id
        * No nulls in critical columns
        * Rating within [1.0, 5.0]
        * lead_time_days > 0

        Returns
        -------
        bool
        """
        self._assert_generated()
        assert self._df is not None
        self._logger.info("Validating supplier dataset …")
        passed = True

        passed &= self._check_no_duplicates(Columns.SUPPLIER_ID)
        passed &= self._check_no_nulls(
            [
                Columns.SUPPLIER_ID,
                Columns.SUPPLIER_NAME,
                Columns.CATEGORY,
                Columns.STATUS,
            ]
        )
        passed &= self._check_positive_values(Columns.LEAD_TIME_DAYS)

        rating_min: float = self._dataset_config.get(
            "suppliers.rating_range.min", default=1.0
        )
        rating_max: float = self._dataset_config.get(
            "suppliers.rating_range.max", default=5.0
        )
        invalid_rating = (
            (self._df[Columns.RATING] < rating_min)
            | (self._df[Columns.RATING] > rating_max)
        ).sum()
        if invalid_rating > 0:
            self._logger.error(
                "Rating out of [%.1f, %.1f] for %d row(s).",
                rating_min,
                rating_max,
                invalid_rating,
            )
            passed = False

        if passed:
            self._logger.info("Supplier validation passed. ✓")
        else:
            self._logger.warning("Supplier validation completed with issues.")
        return passed

    # ------------------------------------------------------------------
    # save
    # ------------------------------------------------------------------

    def save(self) -> Path:
        """Save suppliers dataset to ``data/raw/suppliers.csv``."""
        self._assert_generated()
        self._logger.info("Saving suppliers dataset → %s", self._output_filename)
        path = self._save_to_csv(self._output_filename)
        self._logger.info("Suppliers dataset saved: %s", path)
        return path
