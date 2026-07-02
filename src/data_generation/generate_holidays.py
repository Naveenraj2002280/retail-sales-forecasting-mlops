"""
src/data_generation/generate_holidays.py
=========================================
Retail calendar holiday generator.

Builds a comprehensive holiday / retail-event calendar by combining:

1. **Fixed-date holidays** – same calendar date every year
   (e.g. Christmas, New Year's Day).
2. **Variable holidays** – dates differ by year and are explicitly listed
   in ``dataset_config.yaml`` (e.g. Thanksgiving, Black Friday).

The output is a flat table with one row per (holiday, year) occurrence,
spanning the date range configured in ``config.yaml``.

Schema
------
holiday_id    – unique surrogate key  (HOL-00001 … HOL-NNNNN)
holiday_name  – descriptive name
date          – calendar date of the holiday
holiday_type  – Federal Holiday | Retail Event | Cultural Event | Seasonal Event
impact_level  – High | Medium | Low
is_recurring  – True/False flag
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd

from src.data_generation.base_generator import BaseGenerator
from src.common.yaml_loader import ConfigLoader
from configs.constants import Columns


class HolidayGenerator(BaseGenerator):
    """
    Generates the holiday / retail-event calendar dataset.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.
    """

    def __init__(self, config: ConfigLoader, dataset_config: ConfigLoader) -> None:
        super().__init__(config, dataset_config)
        self._output_filename: str = self._config.get(
            "output_files.holidays", default="holidays.csv"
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
        Generate the holiday calendar dataset.

        Returns
        -------
        pd.DataFrame
        """
        self._logger.info("Generating holiday calendar …")

        start = pd.Timestamp(self._start_date)
        end = pd.Timestamp(self._end_date)
        years = list(range(start.year, end.year + 1))

        holiday_types: List[str] = self._dataset_config.get_required(
            "holidays.holiday_types"
        )
        impact_levels: List[str] = self._dataset_config.get_required(
            "holidays.impact_levels"
        )
        fixed_holidays: List[dict] = self._dataset_config.get_required(
            "holidays.fixed_holidays"
        )
        variable_holidays: List[dict] = self._dataset_config.get_required(
            "holidays.variable_holidays"
        )

        rows: list[dict] = []

        # 1. Fixed holidays – one entry per year in the range
        for holiday in fixed_holidays:
            for year in years:
                try:
                    date = pd.Timestamp(
                        year=year, month=holiday["month"], day=holiday["day"]
                    )
                except ValueError:
                    # Skip invalid dates (e.g. Feb 30)
                    continue
                if start <= date <= end:
                    rows.append(
                        {
                            Columns.HOLIDAY_NAME: holiday["name"],
                            Columns.DATE: date,
                            Columns.HOLIDAY_TYPE: self._rng.choice(holiday_types),
                            Columns.IMPACT_LEVEL: self._rng.choice(impact_levels),
                            Columns.IS_RECURRING: True,
                        }
                    )

        # 2. Variable holidays – use explicit dates from config
        for holiday in variable_holidays:
            for date_str in holiday.get("dates", []):
                date = pd.Timestamp(date_str)
                if start <= date <= end:
                    rows.append(
                        {
                            Columns.HOLIDAY_NAME: holiday["name"],
                            Columns.DATE: date,
                            Columns.HOLIDAY_TYPE: self._rng.choice(holiday_types),
                            Columns.IMPACT_LEVEL: self._rng.choice(impact_levels),
                            Columns.IS_RECURRING: True,
                        }
                    )

        if not rows:
            self._logger.warning(
                "No holidays fell within the configured date range %s → %s.",
                self._start_date,
                self._end_date,
            )

        df = pd.DataFrame(rows)
        df = df.sort_values(Columns.DATE).reset_index(drop=True)

        # Assign surrogate keys
        df.insert(
            0,
            Columns.HOLIDAY_ID,
            [f"HOL-{i:05d}" for i in range(1, len(df) + 1)],
        )

        self._df = df
        self._logger.info(
            "Holiday generation complete: %d rows, %d columns.",
            len(self._df),
            len(self._df.columns),
        )
        return self._df

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self) -> bool:
        """
        Validate the holiday dataset.

        Checks
        ------
        * No duplicate holiday_id values
        * No nulls in critical columns
        * All dates within configured range

        Returns
        -------
        bool
        """
        self._assert_generated()
        assert self._df is not None
        self._logger.info("Validating holiday dataset …")
        passed = True

        passed &= self._check_no_duplicates(Columns.HOLIDAY_ID)
        passed &= self._check_no_nulls(
            [
                Columns.HOLIDAY_ID,
                Columns.HOLIDAY_NAME,
                Columns.DATE,
                Columns.HOLIDAY_TYPE,
            ]
        )

        start = pd.Timestamp(self._start_date)
        end = pd.Timestamp(self._end_date)
        dates = pd.to_datetime(self._df[Columns.DATE])
        out_of_range = ((dates < start) | (dates > end)).sum()
        if out_of_range > 0:
            self._logger.error(
                "Dates outside configured range for %d row(s).", out_of_range
            )
            passed = False

        if passed:
            self._logger.info("Holiday validation passed. ✓")
        else:
            self._logger.warning("Holiday validation completed with issues.")
        return passed

    # ------------------------------------------------------------------
    # save
    # ------------------------------------------------------------------

    def save(self) -> Path:
        """Save holidays dataset to ``data/raw/holidays.csv``."""
        self._assert_generated()
        self._logger.info("Saving holidays dataset → %s", self._output_filename)
        path = self._save_to_csv(self._output_filename)
        self._logger.info("Holidays dataset saved: %s", path)
        return path
