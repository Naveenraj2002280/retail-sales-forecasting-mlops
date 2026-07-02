"""
src/data_ingestion/bronze_loader.py
=====================================
Convenience loader for reading bronze Delta tables.

This module provides ``BronzeLoader``, a thin read-layer on top of
``DeltaWriter``.  It is the single entry-point for downstream stages
(Feature Engineering, Model Training) that need to read bronze tables
without owning ingestion concerns.

Usage
-----
>>> loader = BronzeLoader(spark, config, dataset_config)
>>> products_df = loader.load("products")
>>> sales_df    = loader.load("sales")
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from pyspark.sql import SparkSession, DataFrame

from src.common.yaml_loader import ConfigLoader
from src.common.logger import get_logger
from src.data_ingestion.delta_writer import DeltaWriter
from src.data_ingestion.exceptions import DeltaWriteException

logger: logging.Logger = get_logger(__name__)


class BronzeLoader:
    """
    Reads bronze-layer Delta tables into Spark DataFrames.

    Provides a caching mechanism so that a table referenced multiple times
    within the same pipeline run is not re-read from disk on each access.

    Parameters
    ----------
    spark : SparkSession
    config : ConfigLoader
    dataset_config : ConfigLoader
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
        self._writer = DeltaWriter(spark, config, dataset_config)
        self._cache: Dict[str, DataFrame] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(
        self,
        dataset_name: str,
        cache: bool = True,
    ) -> DataFrame:
        """
        Load the bronze Delta table for *dataset_name*.

        Parameters
        ----------
        dataset_name : str
            Logical dataset name (e.g. ``"products"``).
        cache : bool
            When ``True`` (default), the DataFrame is cached in memory after
            the first read.  Pass ``False`` to bypass the cache.

        Returns
        -------
        DataFrame

        Raises
        ------
        DeltaWriteException
            If the table does not yet exist (run ingestion pipeline first).
        """
        if cache and dataset_name in self._cache:
            logger.debug("Returning cached bronze table: '%s'", dataset_name)
            return self._cache[dataset_name]

        if not self._writer.table_exists(dataset_name):
            raise DeltaWriteException(
                f"Bronze table '{dataset_name}' does not exist. "
                "Run the ingestion pipeline first: "
                "python scripts/run_ingestion.py"
            )

        logger.info("Loading bronze table: '%s'", dataset_name)
        df = self._writer.read_bronze(dataset_name)

        row_count = df.count()
        logger.info(
            "Bronze table loaded: dataset=%s  rows=%d  columns=%d",
            dataset_name,
            row_count,
            len(df.columns),
        )

        if cache:
            self._cache[dataset_name] = df

        return df

    def load_all(self, dataset_names: Optional[list] = None) -> Dict[str, DataFrame]:
        """
        Load multiple bronze tables and return a ``{name: DataFrame}`` dict.

        Parameters
        ----------
        dataset_names : list | None
            Names to load.  When ``None``, loads all datasets listed under
            ``ingestion.datasets`` in ``config.yaml``.

        Returns
        -------
        dict[str, DataFrame]
        """
        if dataset_names is None:
            dataset_names = self._config.get("ingestion.datasets", default=[])

        results: Dict[str, DataFrame] = {}
        for name in dataset_names:
            try:
                results[name] = self.load(name)
            except DeltaWriteException as exc:
                logger.warning("Could not load bronze table '%s': %s", name, exc)

        return results

    def clear_cache(self) -> None:
        """Remove all cached DataFrames."""
        self._cache.clear()
        logger.debug("BronzeLoader cache cleared.")
