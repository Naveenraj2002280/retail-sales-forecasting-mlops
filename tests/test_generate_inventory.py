"""
tests/test_generate_inventory.py
=================================
Unit tests for InventoryGenerator.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_generation.generate_inventory import InventoryGenerator
from configs.constants import Columns


class TestInventoryGenerator:
    """Tests for InventoryGenerator."""

    @pytest.fixture
    def inventory_df(self, config, dataset_config, products_df, stores_df):
        gen = InventoryGenerator(config, dataset_config)
        gen.set_reference_data(products_df=products_df, stores_df=stores_df)
        return gen.generate()

    def test_generate_returns_dataframe(self, inventory_df):
        assert isinstance(inventory_df, pd.DataFrame)

    def test_correct_row_count(self, config, dataset_config, products_df, stores_df):
        gen = InventoryGenerator(config, dataset_config)
        gen.set_reference_data(products_df, stores_df)
        df = gen.generate()
        expected = config.get("data_generation.num_inventory", default=50_000)
        assert len(df) == expected

    def test_raises_without_reference_data(self, config, dataset_config):
        gen = InventoryGenerator(config, dataset_config)
        with pytest.raises(RuntimeError):
            gen.generate()

    def test_no_duplicate_inventory_ids(self, inventory_df):
        assert inventory_df[Columns.INVENTORY_ID].duplicated().sum() == 0

    def test_quantity_on_hand_non_negative(self, inventory_df):
        assert (inventory_df[Columns.QUANTITY_ON_HAND] >= 0).all()

    def test_quantity_available_non_negative(self, inventory_df):
        assert (inventory_df[Columns.QUANTITY_AVAILABLE] >= 0).all()

    def test_available_equals_on_hand_minus_reserved(self, inventory_df):
        computed = (
            inventory_df[Columns.QUANTITY_ON_HAND]
            - inventory_df[Columns.QUANTITY_RESERVED]
        )
        assert (inventory_df[Columns.QUANTITY_AVAILABLE] == computed).all()

    def test_product_fk_valid(self, inventory_df, products_df):
        valid_ids = set(products_df[Columns.PRODUCT_ID])
        assert inventory_df[Columns.PRODUCT_ID].isin(valid_ids).all()

    def test_store_fk_valid(self, inventory_df, stores_df):
        valid_ids = set(stores_df[Columns.STORE_ID])
        assert inventory_df[Columns.STORE_ID].isin(valid_ids).all()

    def test_validate_passes(self, config, dataset_config, products_df, stores_df):
        gen = InventoryGenerator(config, dataset_config)
        gen.set_reference_data(products_df, stores_df)
        gen.generate()
        assert gen.validate() is True
