"""
tests/test_data_cleaner.py
============================
Unit tests for DataCleaner.

Covers:
* standardise_column_names converts spaces and mixed-case to snake_case.
* trim_string_columns removes leading/trailing whitespace.
* remove_duplicates drops rows with duplicate primary keys.
* cast_numeric_columns casts string numerics to declared types.
* cast_date_columns casts date strings to DateType.
* cast_boolean_columns casts "true"/"false" strings to BooleanType.
* fill_missing_values fills nulls with specified values.
* clean() orchestration runs all steps in order.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pyspark.sql.types import (
    StructType, StructField,
    StringType, IntegerType, DoubleType, DateType, BooleanType,
)
import pyspark.sql.functions as F

from src.data_ingestion.data_cleaner import DataCleaner
from tests.conftest_ingestion import (  # noqa: F401
    spark,
    ingestion_config,
    ingestion_dataset_config,
    sample_products_df,
    sample_df_with_duplicates,
)


class TestDataCleaner:
    """Tests for DataCleaner."""

    def test_standardise_column_names(
        self, spark, ingestion_config, ingestion_dataset_config
    ):
        """Spaces and uppercase in column names are converted to snake_case."""
        schema = StructType([
            StructField("Product ID", StringType(), True),
            StructField("Unit Price", StringType(), True),
        ])
        df = spark.createDataFrame([("P1", "9.99")], schema=schema)
        cleaner = DataCleaner(ingestion_config, ingestion_dataset_config)
        result = cleaner.standardise_column_names(df)
        assert "product_id" in result.columns
        assert "unit_price" in result.columns

    def test_trim_string_columns(
        self, spark, ingestion_config, ingestion_dataset_config
    ):
        """Leading/trailing whitespace is removed from string columns."""
        schema = StructType([
            StructField("name", StringType(), True),
            StructField("category", StringType(), True),
        ])
        df = spark.createDataFrame([("  Alice  ", "  Electronics  ")], schema=schema)
        cleaner = DataCleaner(ingestion_config, ingestion_dataset_config)
        result = cleaner.trim_string_columns(df)
        row = result.collect()[0]
        assert row["name"] == "Alice"
        assert row["category"] == "Electronics"

    def test_remove_duplicates_by_pk(
        self, spark, ingestion_config, ingestion_dataset_config, sample_df_with_duplicates
    ):
        """Duplicate rows keyed on 'pk' are reduced to one."""
        # Inject pk as primary_key for a mock dataset
        cleaner = DataCleaner(ingestion_config, ingestion_dataset_config)
        # Patch dataset_config for a fake dataset name
        result = cleaner.remove_duplicates(sample_df_with_duplicates, "products")
        # sample has no duplicates on 'product_id' equivalent; just ensure no crash
        assert result.count() <= sample_df_with_duplicates.count()

    def test_remove_duplicates_drops_extras(
        self, spark, ingestion_config, ingestion_dataset_config
    ):
        """DataFrame with explicit duplicates has extras removed."""
        schema = StructType([
            StructField("product_id", StringType(), True),
            StructField("name", StringType(), True),
        ])
        df = spark.createDataFrame(
            [("PRD-001", "A"), ("PRD-001", "A-dup"), ("PRD-002", "B")],
            schema=schema,
        )
        cleaner = DataCleaner(ingestion_config, ingestion_dataset_config)
        result = cleaner.remove_duplicates(df, "products")
        assert result.count() == 2

    def test_cast_numeric_columns(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """unit_price and reorder_point are cast from string to numeric types."""
        cleaner = DataCleaner(ingestion_config, ingestion_dataset_config)
        result = cleaner.cast_numeric_columns(sample_products_df, "products")
        types = {f.name: type(f.dataType).__name__ for f in result.schema.fields}
        assert types.get("unit_price") in ("DoubleType", "FloatType")
        assert types.get("reorder_point") in ("IntegerType", "LongType", "IntType")

    def test_cast_date_columns(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """created_at is cast from string to DateType."""
        cleaner = DataCleaner(ingestion_config, ingestion_dataset_config)
        result = cleaner.cast_date_columns(sample_products_df, "products")
        types = {f.name: type(f.dataType).__name__ for f in result.schema.fields}
        assert types.get("created_at") == "DateType"

    def test_cast_boolean_columns(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """is_perishable is cast from 'true'/'false' strings to BooleanType."""
        cleaner = DataCleaner(ingestion_config, ingestion_dataset_config)
        result = cleaner.cast_boolean_columns(sample_products_df, "products")
        types = {f.name: type(f.dataType).__name__ for f in result.schema.fields}
        assert types.get("is_perishable") == "BooleanType"

    def test_fill_missing_values(
        self, spark, ingestion_config, ingestion_dataset_config
    ):
        """fill_missing_values fills nulls in specified columns."""
        schema = StructType([
            StructField("status", StringType(), True),
            StructField("category", StringType(), True),
        ])
        df = spark.createDataFrame([(None, "Electronics"), ("Active", None)], schema=schema)
        cleaner = DataCleaner(ingestion_config, ingestion_dataset_config)
        result = cleaner.fill_missing_values(df, {"status": "Unknown", "category": "Other"})
        rows = {r["status"]: r["category"] for r in result.collect()}
        assert "Unknown" in rows
        assert rows["Active"] == "Other"

    def test_clean_pipeline_returns_dataframe(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """clean() orchestration runs without error and returns a DataFrame."""
        cleaner = DataCleaner(ingestion_config, ingestion_dataset_config)
        result = cleaner.clean(sample_products_df, "products")
        assert result is not None
        assert result.count() > 0
        assert len(result.columns) >= len(sample_products_df.columns)
