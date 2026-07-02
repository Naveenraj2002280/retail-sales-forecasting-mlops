"""
src/data_generation/generate_stores.py
=======================================
Synthetic retail store generator.

Produces a store master dataset representing physical retail locations and
virtual/online stores across multiple regions.

Schema
------
store_id         – unique surrogate key  (STR-00001 … STR-NNNNN)
store_name       – human-readable name   (e.g. "North Store 001")
store_type       – Superstore | Express | Online | Warehouse | Specialty
region           – North | South | East | West | Central
city             – generated placeholder city name
state            – two-letter state abbreviation
zip_code         – 5-digit placeholder ZIP
store_size_sqft  – floor area in square feet
employee_count   – number of staff
open_date        – date the store commenced trading
status           – Open | Closed | Renovating
created_at       – record-creation timestamp
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.data_generation.base_generator import BaseGenerator
from src.common.yaml_loader import ConfigLoader
from configs.constants import Columns


class StoreGenerator(BaseGenerator):
    """
    Generates the synthetic store master dataset.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.
    """

    # Static lookup tables – kept here rather than in config because they are
    # purely synthetic placeholders (not business-rule values)
    _US_STATES: List[str] = [
        "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA",
        "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD",
        "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
        "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC",
        "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
    ]

    def __init__(self, config: ConfigLoader, dataset_config: ConfigLoader) -> None:
        super().__init__(config, dataset_config)
        self._num_stores: int = self._config.get(
            "data_generation.num_stores", default=50
        )
        self._output_filename: str = self._config.get(
            "output_files.stores", default="stores.csv"
        )

    # ------------------------------------------------------------------
    # generate
    # ------------------------------------------------------------------

    def generate(self) -> pd.DataFrame:
        """
        Generate the store dataset.

        Returns
        -------
        pd.DataFrame
            DataFrame with one row per store.
        """
        self._logger.info("Generating %d store records …", self._num_stores)

        regions: List[str] = self._dataset_config.get_required("stores.regions")
        store_types: List[str] = self._dataset_config.get_required("stores.store_types")
        statuses: List[str] = self._dataset_config.get_required("stores.statuses")
        open_ratio: float = self._dataset_config.get("stores.open_ratio", default=0.90)
        size_min: int = self._dataset_config.get(
            "stores.store_size_sqft_range.min", default=2000
        )
        size_max: int = self._dataset_config.get(
            "stores.store_size_sqft_range.max", default=150000
        )
        emp_min: int = self._dataset_config.get(
            "stores.employee_count_range.min", default=10
        )
        emp_max: int = self._dataset_config.get(
            "stores.employee_count_range.max", default=500
        )

        n = self._num_stores

        store_ids = [f"STR-{i:05d}" for i in range(1, n + 1)]
        chosen_regions = self._rng.choice(regions, size=n)
        chosen_types = self._rng.choice(store_types, size=n)
        chosen_states = self._rng.choice(self._US_STATES, size=n)

        store_names = [
            f"{reg} {stype} {i:03d}"
            for i, (reg, stype) in enumerate(
                zip(chosen_regions, chosen_types), start=1
            )
        ]
        cities = [f"City_{i:03d}" for i in range(1, n + 1)]
        zip_codes = [
            f"{self._rng.integers(10000, 99999):05d}" for _ in range(n)
        ]

        sizes = self._rng.integers(size_min, size_max + 1, size=n)
        employees = self._rng.integers(emp_min, emp_max + 1, size=n)

        # Open date between 2000 and 2021
        open_start = pd.Timestamp("2000-01-01")
        open_end = pd.Timestamp("2021-12-31")
        span_days = (open_end - open_start).days
        open_days = self._rng.integers(0, span_days, size=n)
        open_dates = [open_start + pd.Timedelta(days=int(d)) for d in open_days]

        # Status
        non_open = [s for s in statuses if s != "Open"]
        closed_weight = (1 - open_ratio) / len(non_open) if non_open else 0
        status_probs = [
            open_ratio if s == "Open" else closed_weight for s in statuses
        ]
        chosen_statuses = self._rng.choice(statuses, size=n, p=np.array(status_probs, dtype=float))

        # Created timestamp (always after open date)
        created_at = [
            od + pd.Timedelta(days=int(self._rng.integers(1, 30)))
            for od in open_dates
        ]

        self._df = pd.DataFrame(
            {
                Columns.STORE_ID: store_ids,
                Columns.STORE_NAME: store_names,
                Columns.STORE_TYPE: chosen_types,
                Columns.REGION: chosen_regions,
                Columns.CITY: cities,
                Columns.STATE: chosen_states,
                Columns.ZIP_CODE: zip_codes,
                Columns.STORE_SIZE_SQFT: sizes,
                Columns.EMPLOYEE_COUNT: employees,
                Columns.OPEN_DATE: open_dates,
                Columns.STATUS: chosen_statuses,
                Columns.CREATED_AT: created_at,
            }
        )

        self._logger.info(
            "Store generation complete: %d rows, %d columns.",
            len(self._df),
            len(self._df.columns),
        )
        return self._df

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self) -> bool:
        """
        Validate the store dataset.

        Checks
        ------
        * No duplicate store_id values
        * No nulls in critical columns
        * store_size_sqft > 0
        * employee_count > 0

        Returns
        -------
        bool
        """
        self._assert_generated()
        assert self._df is not None
        self._logger.info("Validating store dataset …")
        passed = True

        passed &= self._check_no_duplicates(Columns.STORE_ID)
        passed &= self._check_no_nulls(
            [
                Columns.STORE_ID,
                Columns.STORE_NAME,
                Columns.STORE_TYPE,
                Columns.REGION,
                Columns.STATUS,
            ]
        )
        passed &= self._check_positive_values(Columns.STORE_SIZE_SQFT)
        passed &= self._check_positive_values(Columns.EMPLOYEE_COUNT)

        if passed:
            self._logger.info("Store validation passed. ✓")
        else:
            self._logger.warning("Store validation completed with issues.")
        return passed

    # ------------------------------------------------------------------
    # save
    # ------------------------------------------------------------------

    def save(self) -> Path:
        """Save stores dataset to ``data/raw/stores.csv``."""
        self._assert_generated()
        self._logger.info("Saving stores dataset → %s", self._output_filename)
        path = self._save_to_csv(self._output_filename)
        self._logger.info("Stores dataset saved: %s", path)
        return path
