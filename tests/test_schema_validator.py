"""
tests/test_schema_validator.py
================================
Unit tests for SchemaValidator.

Covers:
* validate() returns a passing report when all required columns are present.
* validate() returns a failing report when required columns are missing.
* validate() detects extra (unexpected) columns as warnings, not errors.
* SchemaValidationException is raised on hard failure when raise_on_error=True.
* raise_on_error=False returns the report without raising.
* ValidationReport.summary includes dataset name.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_ingestion.schema_validator import SchemaValidator, ValidationReport
from src.data_ingestion.exceptions import SchemaValidationException
from tests.conftest_ingestion import (  # noqa: F401
    spark,
    ingestion_config,
    ingestion_dataset_config,
    sample_products_df,
)


class TestSchemaValidator:
    """Tests for SchemaValidator."""

    def test_passing_schema_with_required_columns(
        self,
        spark,
        ingestion_config,
        ingestion_dataset_config,
        sample_products_df,
    ):
        """validate() passes when all required columns are present."""
        validator = SchemaValidator(ingestion_config, ingestion_dataset_config)
        report = validator.validate(
            sample_products_df, "products", raise_on_error=False
        )
        assert isinstance(report, ValidationReport)
        assert report.passed, f"Expected pass but got: {report.summary}"

    def test_missing_required_column_fails(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """validate() fails when a required column is dropped."""
        # Drop product_id (required)
        df_no_pk = sample_products_df.drop("product_id")
        validator = SchemaValidator(ingestion_config, ingestion_dataset_config)
        report = validator.validate(df_no_pk, "products", raise_on_error=False)
        assert not report.passed
        assert "product_id" in report.missing_columns

    def test_raises_on_hard_failure(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """SchemaValidationException is raised when raise_on_error=True."""
        df_no_pk = sample_products_df.drop("product_id")
        validator = SchemaValidator(ingestion_config, ingestion_dataset_config)
        with pytest.raises(SchemaValidationException):
            validator.validate(df_no_pk, "products", raise_on_error=True)

    def test_no_raise_when_raise_on_error_false(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """No exception raised when raise_on_error=False even on failure."""
        df_no_pk = sample_products_df.drop("product_id")
        validator = SchemaValidator(ingestion_config, ingestion_dataset_config)
        # Should not raise
        report = validator.validate(df_no_pk, "products", raise_on_error=False)
        assert not report.passed

    def test_extra_columns_are_warnings_not_errors(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """Extra columns not in expected schema trigger warnings only."""
        df_extra = sample_products_df.withColumn(
            "extra_col", sample_products_df["product_id"]
        )
        validator = SchemaValidator(ingestion_config, ingestion_dataset_config)
        report = validator.validate(df_extra, "products", raise_on_error=False)
        # Still passes (extra cols are warnings)
        assert report.passed
        assert "extra_col" in report.extra_columns

    def test_report_summary_contains_dataset_name(
        self, spark, ingestion_config, ingestion_dataset_config, sample_products_df
    ):
        """ValidationReport summary should include the dataset name."""
        validator = SchemaValidator(ingestion_config, ingestion_dataset_config)
        report = validator.validate(
            sample_products_df, "products", raise_on_error=False
        )
        assert "products" in report.summary
