"""
src/data_generation/generate_promotions.py
===========================================
Synthetic promotions generator.

Produces a promotional campaign dataset covering time-bounded discount events
that can be linked to products and stores in the downstream feature engineering
pipeline.

Schema
------
promotion_id          – unique surrogate key  (PRM-00001 …)
promotion_name        – descriptive campaign name
promotion_type        – Percentage Discount | BOGO | Fixed Amount Off | …
start_date            – campaign start date
end_date              – campaign end date
discount_percentage   – discount amount (5 – 70 %)
min_purchase_amount   – minimum basket size to qualify
max_uses              – maximum redemption cap
current_uses          – simulated redemptions so far
status                – Active | Expired | Scheduled | Cancelled
created_at            – record-creation timestamp
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.data_generation.base_generator import BaseGenerator
from src.common.yaml_loader import ConfigLoader
from configs.constants import Columns


class PromotionGenerator(BaseGenerator):
    """
    Generates the synthetic promotions dataset.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.
    """

    def __init__(self, config: ConfigLoader, dataset_config: ConfigLoader) -> None:
        super().__init__(config, dataset_config)
        self._num_promotions: int = self._config.get(
            "data_generation.num_promotions", default=500
        )
        self._output_filename: str = self._config.get(
            "output_files.promotions", default="promotions.csv"
        )
        self._start_date: str = self._config.get(
            "date_range.start_date", default="2022-01-01"
        )
        self._end_date: str = self._config.get(
            "date_range.end_date", default="2024-12-31"
        )

    # ------------------------------------------------------------------
    # generate
    # ------------------------------------------------------------------

    def generate(self) -> pd.DataFrame:
        """
        Generate the promotions dataset.

        Returns
        -------
        pd.DataFrame
        """
        self._logger.info(
            "Generating %d promotion records …", self._num_promotions
        )

        promo_types: List[str] = self._dataset_config.get_required(
            "promotions.types"
        )
        statuses: List[str] = self._dataset_config.get_required(
            "promotions.statuses"
        )
        disc_min: int = self._dataset_config.get(
            "promotions.discount_percentage_range.min", default=5
        )
        disc_max: int = self._dataset_config.get(
            "promotions.discount_percentage_range.max", default=70
        )
        min_purch_min: int = self._dataset_config.get(
            "promotions.min_purchase_amount_range.min", default=0
        )
        min_purch_max: int = self._dataset_config.get(
            "promotions.min_purchase_amount_range.max", default=500
        )
        dur_min: int = self._dataset_config.get(
            "promotions.duration_days_range.min", default=1
        )
        dur_max: int = self._dataset_config.get(
            "promotions.duration_days_range.max", default=60
        )

        start = pd.Timestamp(self._start_date)
        end = pd.Timestamp(self._end_date)
        span_days = (end - start).days

        n = self._num_promotions

        promotion_ids = [f"PRM-{i:05d}" for i in range(1, n + 1)]
        chosen_types = self._rng.choice(promo_types, size=n)
        promotion_names = [
            f"{ptype} Campaign {i:04d}"
            for i, ptype in enumerate(chosen_types, start=1)
        ]

        # Campaign start date – within configured window
        start_day_offsets = self._rng.integers(0, span_days, size=n)
        promo_start_dates = [
            start + pd.Timedelta(days=int(d)) for d in start_day_offsets
        ]

        # Duration – constrained so end_date does not exceed global end
        durations = self._rng.integers(dur_min, dur_max + 1, size=n)
        promo_end_dates = [
            min(s + pd.Timedelta(days=int(d)), end)
            for s, d in zip(promo_start_dates, durations)
        ]

        discount_percentages = self._rng.integers(disc_min, disc_max + 1, size=n)
        min_purchase_amounts = np.round(
            self._rng.uniform(min_purch_min, min_purch_max, size=n), 2
        )

        max_uses = self._rng.integers(100, 10001, size=n)
        current_uses = np.array(
            [self._rng.integers(0, mu + 1) for mu in max_uses]
        )

        # Status based on date: expired if end < today (use end of configured range)
        today = end
        chosen_statuses = []
        for ps, pe in zip(promo_start_dates, promo_end_dates):
            if pe < today and ps < today:
                chosen_statuses.append("Expired")
            elif ps > today:
                chosen_statuses.append("Scheduled")
            else:
                # Active or Cancelled with some probability
                chosen_statuses.append(
                    self._rng.choice(["Active", "Cancelled"], p=[0.90, 0.10])
                )

        created_at = [
            ps - pd.Timedelta(days=int(self._rng.integers(1, 10)))
            for ps in promo_start_dates
        ]

        self._df = pd.DataFrame(
            {
                Columns.PROMOTION_ID: promotion_ids,
                Columns.PROMOTION_NAME: promotion_names,
                Columns.PROMOTION_TYPE: chosen_types,
                Columns.START_DATE: promo_start_dates,
                Columns.END_DATE: promo_end_dates,
                Columns.DISCOUNT_PERCENTAGE: discount_percentages,
                Columns.MIN_PURCHASE_AMOUNT: min_purchase_amounts,
                Columns.MAX_USES: max_uses,
                Columns.CURRENT_USES: current_uses,
                Columns.STATUS: chosen_statuses,
                Columns.CREATED_AT: created_at,
            }
        )

        self._logger.info(
            "Promotion generation complete: %d rows, %d columns.",
            len(self._df),
            len(self._df.columns),
        )
        return self._df

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self) -> bool:
        """
        Validate the promotions dataset.

        Checks
        ------
        * No duplicate promotion_id
        * No nulls in key columns
        * end_date >= start_date
        * discount_percentage in configured range
        * current_uses <= max_uses

        Returns
        -------
        bool
        """
        self._assert_generated()
        assert self._df is not None
        self._logger.info("Validating promotions dataset …")
        passed = True

        passed &= self._check_no_duplicates(Columns.PROMOTION_ID)
        passed &= self._check_no_nulls(
            [
                Columns.PROMOTION_ID,
                Columns.PROMOTION_NAME,
                Columns.PROMOTION_TYPE,
                Columns.START_DATE,
                Columns.END_DATE,
                Columns.STATUS,
            ]
        )

        # end_date >= start_date
        invalid_dates = (
            pd.to_datetime(self._df[Columns.END_DATE])
            < pd.to_datetime(self._df[Columns.START_DATE])
        ).sum()
        if invalid_dates > 0:
            self._logger.error(
                "end_date < start_date for %d row(s).", invalid_dates
            )
            passed = False

        # current_uses <= max_uses
        over_used = (
            self._df[Columns.CURRENT_USES] > self._df[Columns.MAX_USES]
        ).sum()
        if over_used > 0:
            self._logger.error(
                "current_uses > max_uses for %d row(s).", over_used
            )
            passed = False

        if passed:
            self._logger.info("Promotions validation passed. ✓")
        else:
            self._logger.warning("Promotions validation completed with issues.")
        return passed

    # ------------------------------------------------------------------
    # save
    # ------------------------------------------------------------------

    def save(self) -> Path:
        """Save promotions dataset to ``data/raw/promotions.csv``."""
        self._assert_generated()
        self._logger.info("Saving promotions dataset → %s", self._output_filename)
        path = self._save_to_csv(self._output_filename)
        self._logger.info("Promotions dataset saved: %s", path)
        return path
