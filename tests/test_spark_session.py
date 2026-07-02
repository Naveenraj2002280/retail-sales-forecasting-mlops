"""
tests/test_spark_session.py
============================
Unit tests for SparkSessionFactory.

Covers:
* get_or_create() returns a valid SparkSession.
* Calling get_or_create() twice reuses the same session.
* Spark version is accessible.
* Context manager protocol works correctly.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pyspark.sql import SparkSession

from src.data_ingestion.spark_session import SparkSessionFactory
from tests.conftest_ingestion import ingestion_config  # noqa: F401 – fixture import


class TestSparkSessionFactory:
    """Tests for SparkSessionFactory."""

    def test_get_or_create_returns_spark_session(self, ingestion_config):
        factory = SparkSessionFactory(ingestion_config)
        spark = factory.get_or_create()
        assert isinstance(spark, SparkSession), (
            "get_or_create() must return a SparkSession"
        )
        factory.stop()

    def test_get_or_create_is_idempotent(self, ingestion_config):
        """Calling get_or_create() twice returns the same session."""
        factory = SparkSessionFactory(ingestion_config)
        s1 = factory.get_or_create()
        s2 = factory.get_or_create()
        assert s1 is s2, "Second call should return the cached session"
        factory.stop()

    def test_spark_version_accessible(self, ingestion_config):
        factory = SparkSessionFactory(ingestion_config)
        spark = factory.get_or_create()
        assert spark.version, "Spark version string should be non-empty"
        factory.stop()

    def test_context_manager_protocol(self, ingestion_config):
        """Context manager should yield a SparkSession and stop on exit."""
        factory = SparkSessionFactory(ingestion_config)
        with factory as spark:
            assert isinstance(spark, SparkSession)
        # After __exit__ the factory's internal reference is cleared
        assert factory._spark is None
