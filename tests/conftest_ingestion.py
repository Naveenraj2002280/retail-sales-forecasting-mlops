"""
tests/conftest_ingestion.py
============================
Shared pytest fixtures for data-ingestion unit tests.

Provides a lightweight ``SparkSession`` (local mode, minimal shuffle
partitions) and small sample DataFrames that are built from scratch using
PySpark — no CSV files required.

The session-scoped ``spark`` fixture is shared across the entire test run
so that Spark is only started and stopped once.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField,
    StringType, IntegerType, DoubleType, DateType, BooleanType,
)

from src.common.yaml_loader import load_config


# ---------------------------------------------------------------------------
# Spark session (one per test run)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def spark() -> SparkSession:
    """Lightweight local SparkSession for unit tests."""
    session = (
        SparkSession.builder.appName("RetailForecasting-Test")
        .master("local[2]")
        .config(
            "spark.sql.extensions",
            "io.delta.sql.DeltaSparkSessionExtension",
        )
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


# ---------------------------------------------------------------------------
# Config fixtures (reuse from project configs)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def ingestion_config():
    """Loaded config.yaml."""
    return load_config(_ROOT / "configs" / "config.yaml")


@pytest.fixture(scope="session")
def ingestion_dataset_config():
    """Loaded dataset_config.yaml."""
    return load_config(_ROOT / "configs" / "dataset_config.yaml")


# ---------------------------------------------------------------------------
# Minimal sample DataFrames (built inline, no CSV dependency)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def sample_products_df(spark):
    """Small products-like DataFrame for testing validators and cleaners."""
    schema = StructType([
        StructField("product_id", StringType(), False),
        StructField("product_name", StringType(), True),
        StructField("category", StringType(), True),
        StructField("subcategory", StringType(), True),
        StructField("unit_price", StringType(), True),   # raw CSV → string
        StructField("unit_cost", StringType(), True),
        StructField("reorder_point", StringType(), True),
        StructField("max_stock", StringType(), True),
        StructField("lead_time_days", StringType(), True),
        StructField("weight_kg", StringType(), True),
        StructField("is_perishable", StringType(), True),
        StructField("status", StringType(), True),
        StructField("created_at", StringType(), True),
    ])
    rows = [
        ("PRD-00001", "Electronics Item 1", "Electronics", "Smartphones",
         "299.99", "180.00", "50", "500", "7", "0.5", "false", "Active", "2022-03-15"),
        ("PRD-00002", "Clothing Item 2", "Clothing", "Men's Wear",
         "49.99", "25.00", "20", "200", "3", "0.3", "false", "Active", "2022-05-01"),
        ("PRD-00003", "Grocery Item 3", "Groceries", "Fresh Produce",
         "5.99", "2.00", "100", "1000", "1", "1.2", "true", "Active", "2022-01-10"),
    ]
    return spark.createDataFrame(rows, schema=schema)


@pytest.fixture(scope="session")
def sample_sales_df(spark):
    """Small sales-like DataFrame for testing."""
    schema = StructType([
        StructField("sale_id", StringType(), False),
        StructField("product_id", StringType(), True),
        StructField("store_id", StringType(), True),
        StructField("customer_id", StringType(), True),
        StructField("sale_date", StringType(), True),
        StructField("quantity", StringType(), True),
        StructField("unit_price_at_sale", StringType(), True),
        StructField("discount_rate", StringType(), True),
        StructField("discount_amount", StringType(), True),
        StructField("gross_amount", StringType(), True),
        StructField("net_amount", StringType(), True),
        StructField("tax_amount", StringType(), True),
        StructField("total_amount", StringType(), True),
        StructField("payment_method", StringType(), True),
        StructField("channel", StringType(), True),
        StructField("is_return", StringType(), True),
        StructField("status", StringType(), True),
    ])
    rows = [
        ("SAL-0000001", "PRD-00001", "STR-001", "CUS-00001",
         "2023-06-15", "2", "299.99", "0.05", "29.99", "599.98",
         "569.99", "45.60", "615.59", "Credit Card", "In-Store", "false", "Completed"),
        ("SAL-0000002", "PRD-00002", "STR-002", "CUS-00002",
         "2023-07-20", "1", "49.99", "0.0", "0.00", "49.99",
         "49.99", "4.00", "53.99", "Cash", "Online", "false", "Completed"),
        ("SAL-0000003", "PRD-00003", "STR-001", "CUS-00003",
         "2023-08-01", "5", "5.99", "0.1", "2.99", "29.95",
         "26.96", "2.16", "29.12", "Mobile Pay", "Mobile App", "false", "Completed"),
    ]
    return spark.createDataFrame(rows, schema=schema)


@pytest.fixture(scope="session")
def sample_df_with_nulls(spark):
    """DataFrame that deliberately contains nulls for quality-check tests."""
    schema = StructType([
        StructField("id", StringType(), True),
        StructField("value", StringType(), True),
        StructField("amount", StringType(), True),
    ])
    rows = [
        ("ID-001", "foo", "10.0"),
        ("ID-002", None, "20.0"),
        (None, "bar", None),
    ]
    return spark.createDataFrame(rows, schema=schema)


@pytest.fixture(scope="session")
def sample_df_with_duplicates(spark):
    """DataFrame with duplicate primary keys."""
    schema = StructType([
        StructField("pk", StringType(), True),
        StructField("name", StringType(), True),
    ])
    rows = [
        ("A", "alpha"),
        ("A", "alpha-dup"),
        ("B", "beta"),
    ]
    return spark.createDataFrame(rows, schema=schema)
