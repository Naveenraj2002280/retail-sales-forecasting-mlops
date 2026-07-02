"""
tests/test_delta_writer.py
============================
Unit tests for DeltaWriter.

Covers:
* write() persists a DataFrame to a Delta table at the expected path.
* table_exists() returns False before writing, True after.
* read_bronze() reads back what was written.
* write() in append mode increases row count.
* DeltaWriteException is raised when reading a non-existent table.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.data_ingestion.delta_writer import DeltaWriter
from src.data_ingestion.exceptions import DeltaWriteException
from tests.conftest_ingestion import (  # noqa: F401
    spark,
    ingestion_config,
    ingestion_dataset_config,
    sample_products_df,
)


@pytest.fixture()
def writer_with_tmp_path(spark, ingestion_config, ingestion_dataset_config, tmp_path, monkeypatch):
    """DeltaWriter whose bronze base path is redirected to tmp_path."""
    import src.data_ingestion.delta_writer as module
    import src.common.file_utils as fu

    original_resolve = fu.resolve_path

    def mock_resolve(p):
        # Redirect bronze base to tmp_path
        str_p = str(p)
        if "data/bronze" in str_p or "bronze" in str_p.lower():
            return tmp_path / "bronze"
        return original_resolve(p)

    monkeypatch.setattr(fu, "resolve_path", mock_resolve)
    monkeypatch.setattr(module, "resolve_path", mock_resolve)

    # Override config value directly
    writer = DeltaWriter(spark, ingestion_config, ingestion_dataset_config)
    writer._bronze_base = str(tmp_path / "bronze")
    return writer


class TestDeltaWriter:
    """Tests for DeltaWriter."""

    def test_table_does_not_exist_before_write(
        self, writer_with_tmp_path
    ):
        """table_exists() returns False when no Delta table has been written."""
        # Override _resolve_table_path to use tmp dir
        assert not writer_with_tmp_path.table_exists("products")

    def test_write_creates_delta_table(
        self, writer_with_tmp_path, sample_products_df
    ):
        """write() creates a Delta table and table_exists() returns True."""
        path = writer_with_tmp_path.write(
            sample_products_df, "products", write_mode="overwrite"
        )
        assert path  # non-empty path returned
        assert writer_with_tmp_path.table_exists("products")

    def test_write_returns_path_string(
        self, writer_with_tmp_path, sample_products_df
    ):
        """write() returns the absolute path as a string."""
        path = writer_with_tmp_path.write(
            sample_products_df, "products", write_mode="overwrite"
        )
        assert isinstance(path, str)
        assert "products" in path.lower() or "bronze" in path.lower()

    def test_read_bronze_returns_correct_row_count(
        self, writer_with_tmp_path, sample_products_df
    ):
        """read_bronze() reads back the same number of rows that were written."""
        writer_with_tmp_path.write(
            sample_products_df, "products", write_mode="overwrite"
        )
        df = writer_with_tmp_path.read_bronze("products")
        assert df.count() == sample_products_df.count()

    def test_read_bronze_raises_for_missing_table(
        self, writer_with_tmp_path
    ):
        """read_bronze() raises DeltaWriteException for a non-existent table."""
        with pytest.raises(DeltaWriteException):
            writer_with_tmp_path.read_bronze("nonexistent_table")

    def test_append_mode_increases_row_count(
        self, writer_with_tmp_path, sample_products_df
    ):
        """Appending data doubles the row count."""
        writer_with_tmp_path.write(
            sample_products_df, "products", write_mode="overwrite"
        )
        writer_with_tmp_path.write(
            sample_products_df, "products", write_mode="append"
        )
        df = writer_with_tmp_path.read_bronze("products")
        assert df.count() == sample_products_df.count() * 2
