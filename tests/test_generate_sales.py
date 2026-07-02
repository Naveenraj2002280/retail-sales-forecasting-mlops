"""
tests/test_generate_sales.py
=============================
Unit tests for SalesGenerator.

Verifies FK integrity, financial calculation correctness, and that generate()
raises when reference data is absent.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_generation.generate_sales import SalesGenerator
from configs.constants import Columns


class TestSalesGenerator:
    """Tests for SalesGenerator."""

    @pytest.fixture
    def sales_df(self, config, dataset_config, products_df, stores_df, customers_df):
        gen = SalesGenerator(config, dataset_config)
        gen.set_reference_data(
            products_df=products_df,
            stores_df=stores_df,
            customers_df=customers_df,
        )
        return gen.generate()

    def test_generate_returns_dataframe(self, sales_df):
        assert isinstance(sales_df, pd.DataFrame)

    def test_correct_row_count(self, config, dataset_config, products_df, stores_df, customers_df):
        gen = SalesGenerator(config, dataset_config)
        gen.set_reference_data(products_df, stores_df, customers_df)
        df = gen.generate()
        expected = config.get("data_generation.num_sales", default=100_000)
        assert len(df) == expected

    def test_raises_without_reference_data(self, config, dataset_config):
        gen = SalesGenerator(config, dataset_config)
        with pytest.raises(RuntimeError):
            gen.generate()

    def test_no_duplicate_sale_ids(self, sales_df):
        assert sales_df[Columns.SALE_ID].duplicated().sum() == 0

    def test_quantity_positive(self, sales_df):
        assert (sales_df[Columns.QUANTITY] > 0).all()

    def test_total_amount_positive(self, sales_df):
        assert (sales_df[Columns.TOTAL_AMOUNT] > 0).all()

    def test_net_amount_non_negative(self, sales_df):
        assert (sales_df[Columns.NET_AMOUNT] >= 0).all()

    def test_discount_rate_in_range(self, sales_df):
        assert (sales_df[Columns.DISCOUNT_RATE] >= 0).all()
        assert (sales_df[Columns.DISCOUNT_RATE] < 1).all()

    def test_product_fk_valid(self, sales_df, products_df):
        valid_ids = set(products_df[Columns.PRODUCT_ID])
        assert sales_df[Columns.PRODUCT_ID].isin(valid_ids).all()

    def test_store_fk_valid(self, sales_df, stores_df):
        valid_ids = set(stores_df[Columns.STORE_ID])
        assert sales_df[Columns.STORE_ID].isin(valid_ids).all()

    def test_customer_fk_valid(self, sales_df, customers_df):
        valid_ids = set(customers_df[Columns.CUSTOMER_ID])
        assert sales_df[Columns.CUSTOMER_ID].isin(valid_ids).all()

    def test_validate_passes(self, config, dataset_config, products_df, stores_df, customers_df):
        gen = SalesGenerator(config, dataset_config)
        gen.set_reference_data(products_df, stores_df, customers_df)
        gen.generate()
        assert gen.validate() is True
