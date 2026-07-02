"""
src/data_generation/generate_customers.py
==========================================
Synthetic customer master generator.

Produces a realistic customer dataset with demographic and loyalty attributes
suitable for segmentation and lifetime-value modelling.

Schema
------
customer_id        – unique surrogate key  (CUS-000001 … CUS-NNNNNN)
first_name         – placeholder first name
last_name          – placeholder last name
email              – generated placeholder e-mail
phone              – placeholder phone number
gender             – Male | Female | Non-Binary | Prefer not to say
age                – integer age (18–80)
segment            – Premium | Standard | Budget
loyalty_tier       – Gold | Silver | Bronze | None
registration_date  – date of account creation
status             – Active | Inactive | Churned
created_at         – record-creation timestamp
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.data_generation.base_generator import BaseGenerator
from src.common.yaml_loader import ConfigLoader
from configs.constants import Columns


class CustomerGenerator(BaseGenerator):
    """
    Generates the synthetic customer master dataset.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.
    """

    def __init__(self, config: ConfigLoader, dataset_config: ConfigLoader) -> None:
        super().__init__(config, dataset_config)
        self._num_customers: int = self._config.get(
            "data_generation.num_customers", default=5000
        )
        self._output_filename: str = self._config.get(
            "output_files.customers", default="customers.csv"
        )

    # ------------------------------------------------------------------
    # generate
    # ------------------------------------------------------------------

    def generate(self) -> pd.DataFrame:
        """
        Generate the customer dataset.

        Returns
        -------
        pd.DataFrame
        """
        self._logger.info(
            "Generating %d customer records …", self._num_customers
        )

        segments: List[str] = self._dataset_config.get_required("customers.segments")
        genders: List[str] = self._dataset_config.get_required("customers.genders")
        loyalty_tiers: List[str] = self._dataset_config.get_required(
            "customers.loyalty_tier"
        )
        statuses: List[str] = self._dataset_config.get_required("customers.statuses")
        active_ratio: float = self._dataset_config.get(
            "customers.active_ratio", default=0.75
        )
        age_min: int = self._dataset_config.get("customers.age_range.min", default=18)
        age_max: int = self._dataset_config.get("customers.age_range.max", default=80)

        start_date = pd.Timestamp(
            self._config.get("date_range.start_date", default="2022-01-01")
        )
        end_date = pd.Timestamp(
            self._config.get("date_range.end_date", default="2024-12-31")
        )

        n = self._num_customers

        customer_ids = [f"CUS-{i:06d}" for i in range(1, n + 1)]
        first_names = [f"FirstName{i:05d}" for i in range(1, n + 1)]
        last_names = [f"LastName{i:05d}" for i in range(1, n + 1)]
        emails = [
            f"customer{i:06d}@example.com" for i in range(1, n + 1)
        ]
        phones = [
            f"+1-{self._rng.integers(200, 999)}-"
            f"{self._rng.integers(100, 999)}-"
            f"{self._rng.integers(1000, 9999)}"
            for _ in range(n)
        ]

        ages = self._rng.integers(age_min, age_max + 1, size=n)
        chosen_genders = self._rng.choice(genders, size=n)
        chosen_segments = self._rng.choice(segments, size=n)
        chosen_tiers = self._rng.choice(loyalty_tiers, size=n)

        # Registration date within configured date range
        span_days = (end_date - start_date).days
        reg_days = self._rng.integers(0, span_days + 1, size=n)
        registration_dates = [
            start_date + pd.Timedelta(days=int(d)) for d in reg_days
        ]

        # Status – weighted
        non_active = [s for s in statuses if s != "Active"]
        inactive_wt = (1 - active_ratio) / len(non_active) if non_active else 0
        status_probs = [
            active_ratio if s == "Active" else inactive_wt for s in statuses
        ]
        chosen_statuses = self._rng.choice(statuses, size=n, p=np.array(status_probs, dtype=float))

        created_at = [
            rd + pd.Timedelta(days=int(self._rng.integers(0, 5)))
            for rd in registration_dates
        ]

        self._df = pd.DataFrame(
            {
                Columns.CUSTOMER_ID: customer_ids,
                Columns.FIRST_NAME: first_names,
                Columns.LAST_NAME: last_names,
                Columns.EMAIL: emails,
                Columns.PHONE: phones,
                Columns.GENDER: chosen_genders,
                Columns.AGE: ages,
                Columns.SEGMENT: chosen_segments,
                Columns.LOYALTY_TIER: chosen_tiers,
                Columns.REGISTRATION_DATE: registration_dates,
                Columns.STATUS: chosen_statuses,
                Columns.CREATED_AT: created_at,
            }
        )

        self._logger.info(
            "Customer generation complete: %d rows, %d columns.",
            len(self._df),
            len(self._df.columns),
        )
        return self._df

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self) -> bool:
        """
        Validate the customer dataset.

        Checks
        ------
        * No duplicate customer_id
        * No nulls in critical columns
        * Email uniqueness
        * Age within configured range

        Returns
        -------
        bool
        """
        self._assert_generated()
        assert self._df is not None
        self._logger.info("Validating customer dataset …")
        passed = True

        passed &= self._check_no_duplicates(Columns.CUSTOMER_ID)
        passed &= self._check_no_duplicates(Columns.EMAIL)
        passed &= self._check_no_nulls(
            [
                Columns.CUSTOMER_ID,
                Columns.FIRST_NAME,
                Columns.LAST_NAME,
                Columns.EMAIL,
                Columns.STATUS,
            ]
        )

        age_min: int = self._dataset_config.get("customers.age_range.min", default=18)
        age_max: int = self._dataset_config.get("customers.age_range.max", default=80)
        invalid_age = (
            (self._df[Columns.AGE] < age_min) | (self._df[Columns.AGE] > age_max)
        ).sum()
        if invalid_age > 0:
            self._logger.error(
                "Age out of range [%d, %d] for %d row(s).",
                age_min,
                age_max,
                invalid_age,
            )
            passed = False

        if passed:
            self._logger.info("Customer validation passed. ✓")
        else:
            self._logger.warning("Customer validation completed with issues.")
        return passed

    # ------------------------------------------------------------------
    # save
    # ------------------------------------------------------------------

    def save(self) -> Path:
        """Save customers dataset to ``data/raw/customers.csv``."""
        self._assert_generated()
        self._logger.info("Saving customers dataset → %s", self._output_filename)
        path = self._save_to_csv(self._output_filename)
        self._logger.info("Customers dataset saved: %s", path)
        return path
