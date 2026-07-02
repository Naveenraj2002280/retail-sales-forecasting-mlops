"""
src/data_ingestion/csv_reader.py
==================================
Reusable PySpark CSV reader for the data ingestion pipeline.

Responsibilities
----------------
* Read any CSV file from ``data/raw/`` into a Spark ``DataFrame``.
* Apply explicit DDL schemas (never infer from data in production).
* Surface all CSV read options (header, delimiter, encoding, mode) from
  YAML configuration — no hardcoded values.
* Raise meaningful, typed exceptions on missing files or empty reads.

Usage
-----
>>> from src.data_ingestion.csv_reader import CSVReader
>>> reader = CSVReader(spark, config, dataset_config)
>>> df = reader.read("products")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.types import StructType

from src.common.yaml_loader import ConfigLoader
from src.common.file_utils import resolve_path
from src.common.logger import get_logger
from src.data_ingestion.exceptions import (
    DataSourceNotFoundException,
    EmptyDatasetException,
)

logger: logging.Logger = get_logger(__name__)


class CSVReader:
    """
    Reads CSV files into Spark DataFrames using project configuration.

    Parameters
    ----------
    spark : SparkSession
        Active Spark session.
    config : ConfigLoader
        Loaded ``config.yaml``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.
    """

    def __init__(
        self,
        spark: SparkSession,
        config: ConfigLoader,
        dataset_config: ConfigLoader,
    ) -> None:
        self._spark = spark
        self._config = config
        self._dataset_config = dataset_config

        # Global CSV options from config.yaml
        self._header: bool = self._config.get("ingestion.csv.header", default=True)
        self._infer_schema: bool = self._config.get(
            "ingestion.csv.infer_schema", default=False
        )
        self._delimiter: str = self._config.get(
            "ingestion.csv.delimiter", default=","
        )
        self._encoding: str = self._config.get(
            "ingestion.csv.encoding", default="UTF-8"
        )
        self._mode: str = self._config.get(
            "ingestion.csv.mode", default="PERMISSIVE"
        )
        self._raw_data_dir: str = self._config.get(
            "paths.raw_data_dir", default="data/raw"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def read(
        self,
        dataset_name: str,
        schema: Optional[StructType] = None,
        source_path: Optional[str] = None,
    ) -> DataFrame:
        """
        Read a CSV file for *dataset_name* and return a Spark DataFrame.

        Parameters
        ----------
        dataset_name : str
            Logical dataset name (e.g. ``"products"``).  Used to look up
            the source file name from ``dataset_config.yaml``.
        schema : StructType | None
            Explicit Spark schema.  When ``None`` the DDL string from
            ``dataset_config.yaml`` is used; if that is also absent the
            reader falls back to schema inference.
        source_path : str | None
            Explicit absolute or project-relative path to the CSV file.
            When ``None`` the path is constructed from config.

        Returns
        -------
        DataFrame
            Non-empty Spark DataFrame.

        Raises
        ------
        DataSourceNotFoundException
            If the CSV file does not exist on disk.
        EmptyDatasetException
            If the file exists but contains zero data rows.
        """
        file_path = self._resolve_source_path(dataset_name, source_path)
        self._assert_file_exists(file_path, dataset_name)

        effective_schema = schema or self._load_ddl_schema(dataset_name)

        logger.info(
            "Reading CSV: dataset=%s  path=%s  schema=%s",
            dataset_name,
            file_path,
            "explicit" if effective_schema else "inferred",
        )

        reader = (
            self._spark.read.option("header", str(self._header).lower())
            .option("delimiter", self._delimiter)
            .option("encoding", self._encoding)
            .option("mode", self._mode)
        )

        if effective_schema is not None:
            reader = reader.schema(effective_schema)
        else:
            reader = reader.option("inferSchema", str(self._infer_schema).lower())

        df: DataFrame = reader.csv(str(file_path))

        row_count = df.count()
        if row_count == 0:
            raise EmptyDatasetException(
                f"Dataset '{dataset_name}' loaded zero rows from {file_path}."
            )

        logger.info(
            "CSV loaded successfully: dataset=%s  rows=%d  columns=%d",
            dataset_name,
            row_count,
            len(df.columns),
        )
        return df

    def read_with_path(self, file_path: str, schema: Optional[StructType] = None) -> DataFrame:
        """
        Read a CSV from an explicit file path (bypasses dataset config lookup).

        Parameters
        ----------
        file_path : str
            Absolute or project-relative path to the CSV file.
        schema : StructType | None
            Optional explicit schema.

        Returns
        -------
        DataFrame
        """
        resolved = resolve_path(file_path)
        self._assert_file_exists(resolved, file_path)

        reader = (
            self._spark.read.option("header", str(self._header).lower())
            .option("delimiter", self._delimiter)
            .option("encoding", self._encoding)
            .option("mode", self._mode)
        )

        if schema is not None:
            reader = reader.schema(schema)
        else:
            reader = reader.option("inferSchema", "true")

        return reader.csv(str(resolved))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_source_path(
        self, dataset_name: str, override: Optional[str]
    ) -> Path:
        """Determine the absolute path to the source CSV file."""
        if override:
            return resolve_path(override)

        source_file: str = self._dataset_config.get(
            f"ingestion.{dataset_name}.source_file",
            default=f"{dataset_name}.csv",
        )
        return resolve_path(self._raw_data_dir) / source_file

    def _assert_file_exists(self, path: Path, label: str) -> None:
        """Raise ``DataSourceNotFoundException`` if *path* does not exist."""
        if not path.exists():
            raise DataSourceNotFoundException(
                f"Source CSV not found for '{label}': {path}\n"
                "Run the data generation pipeline first: "
                "python scripts/run_data_generation.py"
            )

    def _load_ddl_schema(self, dataset_name: str) -> Optional[StructType]:
        """
        Load the DDL schema string from dataset_config and parse it into a
        ``StructType``.  Returns ``None`` if no schema is configured.
        """
        ddl: Optional[str] = self._dataset_config.get(
            f"ingestion.{dataset_name}.schema"
        )
        if not ddl:
            logger.warning(
                "No explicit schema configured for '%s'; will infer.", dataset_name
            )
            return None

        # Strip YAML block-scalar whitespace
        ddl_clean = " ".join(ddl.split())
        try:
            return StructType.fromDDL(ddl_clean)
        except Exception as exc:
            logger.error(
                "Failed to parse DDL schema for '%s': %s", dataset_name, exc
            )
            return None
