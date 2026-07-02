"""
tests/test_generate_stores.py
==============================
Unit tests for StoreGenerator.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_generation.generate_stores import StoreGenerator
from configs.constants import Columns


class TestStoreGenerator:
    """Tests for StoreGenerator."""

    def test_generate_returns_dataframe(self, config, dataset_config):
        gen = StoreGenerator(config, dataset_config)
        df = gen.generate()
        assert isinstance(df, pd.DataFrame)

    def test_correct_row_count(self, config, dataset_config):
        gen = StoreGenerator(config, dataset_config)
        df = gen.generate()
        expected = config.get("data_generation.num_stores", default=50)
        assert len(df) == expected

    def test_no_duplicate_store_ids(self, stores_df):
        assert stores_df[Columns.STORE_ID].duplicated().sum() == 0

    def test_required_columns_present(self, stores_df):
        required = [
            Columns.STORE_ID,
            Columns.STORE_NAME,
            Columns.STORE_TYPE,
            Columns.REGION,
            Columns.CITY,
            Columns.STATE,
            Columns.STATUS,
        ]
        for col in required:
            assert col in stores_df.columns, f"Missing column: {col}"

    def test_store_size_positive(self, stores_df):
        assert (stores_df[Columns.STORE_SIZE_SQFT] > 0).all()

    def test_employee_count_positive(self, stores_df):
        assert (stores_df[Columns.EMPLOYEE_COUNT] > 0).all()

    def test_no_null_critical_columns(self, stores_df):
        for col in [Columns.STORE_ID, Columns.REGION, Columns.STATUS]:
            assert stores_df[col].isnull().sum() == 0

    def test_validate_passes(self, config, dataset_config):
        gen = StoreGenerator(config, dataset_config)
        gen.generate()
        assert gen.validate() is True
