"""
tests/test_generate_holidays.py
================================
Unit tests for HolidayGenerator.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_generation.generate_holidays import HolidayGenerator
from configs.constants import Columns


class TestHolidayGenerator:
    """Tests for HolidayGenerator."""

    @pytest.fixture
    def holidays_df(self, config, dataset_config):
        gen = HolidayGenerator(config, dataset_config)
        return gen.generate()

    def test_generate_returns_dataframe(self, holidays_df):
        assert isinstance(holidays_df, pd.DataFrame)

    def test_dataframe_non_empty(self, holidays_df):
        assert len(holidays_df) > 0

    def test_no_duplicate_holiday_ids(self, holidays_df):
        assert holidays_df[Columns.HOLIDAY_ID].duplicated().sum() == 0

    def test_required_columns_present(self, holidays_df):
        for col in [
            Columns.HOLIDAY_ID,
            Columns.HOLIDAY_NAME,
            Columns.DATE,
            Columns.HOLIDAY_TYPE,
            Columns.IMPACT_LEVEL,
            Columns.IS_RECURRING,
        ]:
            assert col in holidays_df.columns, f"Missing column: {col}"

    def test_dates_within_range(self, config, holidays_df):
        start = pd.Timestamp(config.get("date_range.start_date"))
        end = pd.Timestamp(config.get("date_range.end_date"))
        dates = pd.to_datetime(holidays_df[Columns.DATE])
        assert (dates >= start).all()
        assert (dates <= end).all()

    def test_validate_passes(self, config, dataset_config):
        gen = HolidayGenerator(config, dataset_config)
        gen.generate()
        assert gen.validate() is True
