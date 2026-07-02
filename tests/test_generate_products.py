"""
tests/test_generate_products.py
================================
Unit tests for ProductGenerator.

Covers:
* DataFrame is non-empty after generate()
* Correct number of rows
* No duplicate product_id values
* Required columns are present
* unit_price > unit_cost for every row
* reorder_point < max_stock for every row
* validate() returns True
* save() writes a CSV file to data/raw/
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_generation.generate_products import ProductGenerator
from configs.constants import Columns


class TestProductGenerator:
    """Tests for ProductGenerator."""

    def test_generate_returns_dataframe(self, config, dataset_config):
        gen = ProductGenerator(config, dataset_config)
        df = gen.generate()
        assert isinstance(df, pd.DataFrame), "generate() must return a DataFrame"

    def test_generate_correct_row_count(self, config, dataset_config):
        gen = ProductGenerator(config, dataset_config)
        df = gen.generate()
        expected = config.get("data_generation.num_products", default=200)
        assert len(df) == expected, (
            f"Expected {expected} rows, got {len(df)}"
        )

    def test_no_duplicate_product_ids(self, products_df):
        assert products_df[Columns.PRODUCT_ID].duplicated().sum() == 0

    def test_required_columns_present(self, products_df):
        required = [
            Columns.PRODUCT_ID,
            Columns.PRODUCT_NAME,
            Columns.CATEGORY,
            Columns.SUBCATEGORY,
            Columns.UNIT_PRICE,
            Columns.UNIT_COST,
            Columns.REORDER_POINT,
            Columns.MAX_STOCK,
            Columns.STATUS,
        ]
        for col in required:
            assert col in products_df.columns, f"Missing column: {col}"

    def test_unit_price_greater_than_cost(self, products_df):
        assert (products_df[Columns.UNIT_PRICE] > products_df[Columns.UNIT_COST]).all()

    def test_reorder_point_less_than_max_stock(self, products_df):
        assert (
            products_df[Columns.REORDER_POINT] < products_df[Columns.MAX_STOCK]
        ).all()

    def test_no_null_critical_columns(self, products_df):
        for col in [Columns.PRODUCT_ID, Columns.UNIT_PRICE, Columns.STATUS]:
            assert products_df[col].isnull().sum() == 0, f"Nulls in {col}"

    def test_validate_passes(self, config, dataset_config):
        gen = ProductGenerator(config, dataset_config)
        gen.generate()
        assert gen.validate() is True

    def test_save_creates_file(self, config, dataset_config, tmp_path, monkeypatch):
        """save() should create a CSV file in the configured raw data dir."""
        import src.common.file_utils as fu

        # Redirect raw_data_dir to a temporary directory for this test
        original_resolve = fu.resolve_path

        def mock_resolve(p):
            if "data/raw" in str(p) or str(p).endswith("raw"):
                return tmp_path
            return original_resolve(p)

        monkeypatch.setattr(fu, "resolve_path", mock_resolve)

        gen = ProductGenerator(config, dataset_config)
        # Point output dir to tmp_path
        gen._raw_data_dir = str(tmp_path)
        gen.generate()
        out = gen.save()

        assert out.exists(), f"Expected file at {out}"
        assert out.suffix == ".csv"
