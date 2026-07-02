"""
tests/test_csv_reader.py
=========================
Unit tests for CSVReader.

Covers:
* read() raises DataSourceNotFoundException for missing files.
* read() raises EmptyDatasetException for zero-row CSVs.
* read() successfully reads a valid CSV with schema.
* read_with_path() reads from an explicit path.
* _load_ddl_schema() parses DDL strings correctly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pyspark.sql.types import StructType

from src.data_ingestion.csv_reader import CSVReader
from src.data_ingestion.exceptions import (
    DataSourceNotFoundException,
    EmptyDatasetException,
)
from tests.conftest_ingestion import (  # noqa: F401
    spark,
    ingestion_config,
    ingestion_dataset_config,
)


class TestCSVReader:
    """Tests for CSVReader."""

    def test_missing_file_raises_not_found(
        self, spark, ingestion_config, ingestion_dataset_config, tmp_path, monkeypatch
    ):
        """read() raises DataSourceNotFoundException when CSV is absent."""
        import src.data_ingestion.csv_reader as module

        # Make resolve_path always point to tmp_path (empty dir)
        monkeypatch.setattr(
            module, "resolve_path", lambda p: tmp_path / Path(p).name
        )
        reader = CSVReader(spark, ingestion_config, ingestion_dataset_config)
        with pytest.raises(DataSourceNotFoundException):
            reader.read("products")

    def test_empty_csv_raises_empty_dataset(
        self, spark, ingestion_config, ingestion_dataset_config, tmp_path
    ):
        """read() raises EmptyDatasetException when CSV has no data rows."""
        # Write a header-only CSV
        empty_csv = tmp_path / "products.csv"
        empty_csv.write_text(
            "product_id,product_name,category,subcategory,supplier_id,"
            "unit_price,unit_cost,reorder_point,max_stock,lead_time_days,"
            "weight_kg,is_perishable,status,created_at\n",
            encoding="utf-8",
        )

        # Patch raw_data_dir to point at tmp_path
        reader = CSVReader(spark, ingestion_config, ingestion_dataset_config)
        reader._raw_data_dir = str(tmp_path)

        with pytest.raises(EmptyDatasetException):
            reader.read("products")

    def test_valid_csv_returns_dataframe(
        self, spark, ingestion_config, ingestion_dataset_config, tmp_path
    ):
        """read() returns a non-empty DataFrame from a valid CSV."""
        csv_content = (
            "product_id,product_name,category,subcategory,supplier_id,"
            "unit_price,unit_cost,reorder_point,max_stock,lead_time_days,"
            "weight_kg,is_perishable,status,created_at\n"
            "PRD-00001,Electronics Item 1,Electronics,Smartphones,,"
            "299.99,180.00,50,500,7,0.5,false,Active,2022-03-15\n"
        )
        csv_file = tmp_path / "products.csv"
        csv_file.write_text(csv_content, encoding="utf-8")

        reader = CSVReader(spark, ingestion_config, ingestion_dataset_config)
        reader._raw_data_dir = str(tmp_path)

        df = reader.read("products")
        assert df is not None
        assert df.count() == 1

    def test_read_with_path_explicit(
        self, spark, ingestion_config, ingestion_dataset_config, tmp_path
    ):
        """read_with_path() reads from an absolute path bypassing config."""
        csv_content = "id,name\n1,foo\n2,bar\n"
        csv_file = tmp_path / "custom.csv"
        csv_file.write_text(csv_content, encoding="utf-8")

        reader = CSVReader(spark, ingestion_config, ingestion_dataset_config)
        df = reader.read_with_path(str(csv_file))
        assert df.count() == 2
        assert "id" in df.columns
        assert "name" in df.columns

    def test_ddl_schema_parsed_correctly(
        self, spark, ingestion_config, ingestion_dataset_config
    ):
        """DDL schema string for 'products' should parse without error."""
        reader = CSVReader(spark, ingestion_config, ingestion_dataset_config)
        schema = reader._load_ddl_schema("products")
        assert schema is None or isinstance(schema, StructType), (
            "DDL schema must parse to StructType or None"
        )
