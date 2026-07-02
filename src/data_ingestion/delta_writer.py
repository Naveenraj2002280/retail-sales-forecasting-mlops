"""
src/data_ingestion/delta_writer.py
=====================================
Delta Lake writer for the bronze ingestion layer.

Responsibilities
----------------
* Write a Spark DataFrame to a Delta table at the configured bronze path.
* Support ``overwrite`` and ``append`` write modes from config.
* Apply partition columns declared in ``dataset_config.yaml``.
* Enable schema merging for schema evolution support.
* Provide a ``table_exists()`` utility for pre-flight checks.
* Log all write metadata (rows, columns, path, mode).

Design
------
``DeltaWriter`` is a lightweight service.  It has no business logic beyond
orchestrating the Delta write — all schema and cleaning decisions are
handled upstream by ``DataCleaner`` and ``SchemaValidator``.

Usage
-----
>>> writer = DeltaWriter(spark, config, dataset_config)
>>> writer.write(clean_df, "products")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

from pyspark.sql import SparkSession, DataFrame

from src.common.yaml_loader import ConfigLoader
from src.common.file_utils import resolve_path
from src.common.logger import get_logger
from src.data_ingestion.exceptions import DeltaWriteException

logger: logging.Logger = get_logger(__name__)


class DeltaWriter:
    """
    Writes Spark DataFrames to Delta Lake tables in the bronze layer.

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

        self._bronze_base: str = self._config.get(
            "ingestion.bronze_base_path", default="data/bronze"
        )
        self._write_mode: str = self._config.get(
            "ingestion.delta.write_mode", default="overwrite"
        )
        self._merge_schema: bool = self._config.get(
            "ingestion.delta.merge_schema", default=True
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def write(
        self,
        df: DataFrame,
        dataset_name: str,
        write_mode: Optional[str] = None,
    ) -> str:
        """
        Write *df* to the bronze Delta table for *dataset_name*.

        Parameters
        ----------
        df : DataFrame
            Cleaned DataFrame to persist.
        dataset_name : str
            Logical dataset name.  Used to resolve the table path and
            partition columns from config.
        write_mode : str | None
            Override the configured write mode (``"overwrite"`` or
            ``"append"``).  When ``None``, uses the value from
            ``config.yaml``.

        Returns
        -------
        str
            Absolute path of the Delta table directory.

        Raises
        ------
        DeltaWriteException
            On any Spark / Delta write failure.
        """
        table_path = self._resolve_table_path(dataset_name)
        partition_cols: List[str] = self._dataset_config.get(
            f"ingestion.{dataset_name}.partition_by", default=[]
        )
        # Filter partition cols to those actually present
        partition_cols = [c for c in partition_cols if c in df.columns]
        mode = write_mode or self._write_mode

        logger.info(
            "Writing Delta table: dataset=%s  path=%s  mode=%s  "
            "partition_by=%s  rows=%s  cols=%d",
            dataset_name,
            table_path,
            mode,
            partition_cols or "none",
            df.count(),
            len(df.columns),
        )

        try:
            writer = (
                df.write.format("delta")
                .mode(mode)
                .option("mergeSchema", str(self._merge_schema).lower())
            )

            if partition_cols:
                writer = writer.partitionBy(*partition_cols)

            writer.save(str(table_path))

            logger.info(
                "Delta table written successfully: %s ✓", table_path
            )
        except Exception as exc:
            raise DeltaWriteException(
                f"Failed to write Delta table for '{dataset_name}' "
                f"at '{table_path}': {exc}"
            ) from exc

        return str(table_path)

    def table_exists(self, dataset_name: str) -> bool:
        """
        Return ``True`` if a Delta table already exists for *dataset_name*.

        Parameters
        ----------
        dataset_name : str

        Returns
        -------
        bool
        """
        table_path = self._resolve_table_path(dataset_name)
        delta_log = table_path / "_delta_log"
        exists = delta_log.is_dir()
        logger.debug(
            "Table existence check for '%s': %s (%s)",
            dataset_name,
            exists,
            table_path,
        )
        return exists

    def read_bronze(self, dataset_name: str) -> DataFrame:
        """
        Read the bronze Delta table for *dataset_name* into a DataFrame.

        Useful for foreign-key validation steps that need reference tables.

        Parameters
        ----------
        dataset_name : str

        Returns
        -------
        DataFrame

        Raises
        ------
        DeltaWriteException
            If the table does not exist.
        """
        table_path = self._resolve_table_path(dataset_name)
        if not (table_path / "_delta_log").is_dir():
            raise DeltaWriteException(
                f"Bronze table for '{dataset_name}' not found at: {table_path}"
            )
        logger.debug("Reading bronze table: %s", table_path)
        return self._spark.read.format("delta").load(str(table_path))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _resolve_table_path(self, dataset_name: str) -> Path:
        """Resolve the absolute Delta table directory for *dataset_name*."""
        bronze_sub: str = self._dataset_config.get(
            f"ingestion.{dataset_name}.bronze_path",
            default=dataset_name,
        )
        return resolve_path(self._bronze_base) / bronze_sub
