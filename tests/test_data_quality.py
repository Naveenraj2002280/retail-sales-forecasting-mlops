"""
tests/test_data_quality.py
============================
Unit tests for DataQualityChecker.

Covers:
* check_null_ratio passes when ratio is below threshold.
* check_null_ratio fails when ratio exceeds threshold.
* check_duplicate_ratio passes when no duplicates.
* check_duplicate_ratio fails when duplicates exceed threshold.
* check_non_negative passes for all-positive data.
* check_non_negative fails when negatives exist.
* check_date_validity passes for valid date strings.
* run_all_checks returns QualityReport with correct passed/failed state.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pyspark.sql.types import StructType, StructField, StringType, DoubleType

from src.data_ingestion.data_quality import DataQualityChecker, QualityReport, CheckResult
from configs.constants import QualityCheckType
from tests.conftest_ingestion import (  # noqa: F401
    spark,
    ingestion_config,
    ingestion_dataset_config,
    sample_products_df,
    sample_df_with_nulls,
    sample_df_with_duplicates,
)


class TestDataQualityChecker:
    """Tests for DataQualityChecker."""

    def test_null_check_passes_below_threshold(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """No nulls in product_id → null ratio check should pass."""
        checker = DataQualityChecker(ingestion_config, ingestion_dataset_config)
        result = checker.check_null_ratio(sample_products_df, "product_id", total_rows=3)
        assert result.passed
        assert result.check_type == QualityCheckType.NULL_CHECK

    def test_null_check_fails_above_threshold(
        self, spark, ingestion_config, ingestion_dataset_config, sample_df_with_nulls
    ):
        """33% nulls in 'id' column should exceed 5% threshold and fail."""
        checker = DataQualityChecker(ingestion_config, ingestion_dataset_config)
        result = checker.check_null_ratio(sample_df_with_nulls, "id", total_rows=3)
        # 1 out of 3 = 33.3% > 5% threshold
        assert not result.passed
        assert result.metric_value > result.threshold

    def test_duplicate_check_passes_no_duplicates(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """All product_ids are unique → duplicate check should pass."""
        checker = DataQualityChecker(ingestion_config, ingestion_dataset_config)
        result = checker.check_duplicate_ratio(
            sample_products_df, "product_id", total_rows=3
        )
        assert result.passed
        assert result.check_type == QualityCheckType.DUPLICATE_CHECK

    def test_duplicate_check_fails_with_duplicates(
        self, spark, ingestion_config, ingestion_dataset_config, sample_df_with_duplicates
    ):
        """33% duplicates (1 of 3 rows) should exceed 1% threshold."""
        checker = DataQualityChecker(ingestion_config, ingestion_dataset_config)
        result = checker.check_duplicate_ratio(
            sample_df_with_duplicates, "pk", total_rows=3
        )
        assert not result.passed

    def test_non_negative_passes_positive_values(
        self, spark, ingestion_config, ingestion_dataset_config
    ):
        """All positive amounts should pass the non-negative check."""
        schema = StructType([
            StructField("amount", DoubleType(), True),
        ])
        df = spark.createDataFrame([(10.0,), (20.0,), (0.0,)], schema=schema)
        checker = DataQualityChecker(ingestion_config, ingestion_dataset_config)
        result = checker.check_non_negative(df, "amount")
        assert result.passed

    def test_non_negative_fails_with_negative_values(
        self, spark, ingestion_config, ingestion_dataset_config
    ):
        """A negative amount should cause the check to fail."""
        schema = StructType([
            StructField("amount", DoubleType(), True),
        ])
        df = spark.createDataFrame([(10.0,), (-5.0,), (20.0,)], schema=schema)
        checker = DataQualityChecker(ingestion_config, ingestion_dataset_config)
        result = checker.check_non_negative(df, "amount")
        assert not result.passed

    def test_date_validity_passes_valid_dates(
        self, spark, ingestion_config, ingestion_dataset_config
    ):
        """All valid date strings should produce zero unparseable values."""
        schema = StructType([StructField("created_at", StringType(), True)])
        df = spark.createDataFrame(
            [("2022-01-01",), ("2023-06-15",), ("2024-12-31",)],
            schema=schema,
        )
        checker = DataQualityChecker(ingestion_config, ingestion_dataset_config)
        result = checker.check_date_validity(df, "created_at", total_rows=3)
        assert result.passed

    def test_run_all_checks_returns_quality_report(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """run_all_checks returns a QualityReport with check results populated."""
        checker = DataQualityChecker(ingestion_config, ingestion_dataset_config)
        report = checker.run_all_checks(sample_products_df, "products")
        assert isinstance(report, QualityReport)
        assert report.dataset_name == "products"
        assert report.total_rows == 3
        assert len(report.check_results) > 0

    def test_quality_report_summary_is_string(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """QualityReport.summary() returns a non-empty string."""
        checker = DataQualityChecker(ingestion_config, ingestion_dataset_config)
        report = checker.run_all_checks(sample_products_df, "products")
        summary = report.summary()
        assert isinstance(summary, str)
        assert "products" in summary
