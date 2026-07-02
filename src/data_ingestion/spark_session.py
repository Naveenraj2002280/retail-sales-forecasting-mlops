"""
src/data_ingestion/spark_session.py
=====================================
Reusable Spark session factory for the data ingestion pipeline.

Responsibilities
----------------
* Build and return a singleton ``SparkSession`` from YAML-driven config.
* Configure Delta Lake extensions, adaptive query execution, and shuffle
  partition count without any hardcoded values.
* Provide a clean ``stop()`` method for graceful shutdown in scripts and tests.

All Spark configuration keys are centralised in ``configs/constants.py``
(``SparkConfig``); all values come from ``configs/config.yaml``
(``ingestion.spark.*``).

Usage
-----
>>> from src.data_ingestion.spark_session import SparkSessionFactory
>>> from src.common.yaml_loader import load_config
>>> cfg = load_config("configs/config.yaml")
>>> spark = SparkSessionFactory(cfg).get_or_create()
"""

from __future__ import annotations

import logging
from typing import Optional

from pyspark.sql import SparkSession

from src.common.yaml_loader import ConfigLoader
from src.common.logger import get_logger
from configs.constants import SparkConfig

logger: logging.Logger = get_logger(__name__)


class SparkSessionFactory:
    """
    Factory that builds a ``SparkSession`` from project configuration.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml`` accessor.  The factory reads all values
        from the ``ingestion.spark`` namespace.

    Notes
    -----
    Only one ``SparkSession`` per JVM process is meaningful.  This class
    uses ``getOrCreate()`` so repeated calls in the same process are safe.
    """

    def __init__(self, config: ConfigLoader) -> None:
        self._config = config
        self._spark: Optional[SparkSession] = None
        self._app_name: str = self._config.get(
            "ingestion.spark.app_name",
            default="RetailSalesForecasting-Ingestion",
        )
        self._master: str = self._config.get(
            "ingestion.spark.master", default="local[*]"
        )
        self._shuffle_partitions: int = self._config.get(
            "ingestion.spark.shuffle_partitions", default=8
        )
        self._aqe_enabled: bool = self._config.get(
            "ingestion.spark.adaptive_query_execution", default=True
        )
        self._log_level: str = self._config.get(
            "ingestion.spark.log_level", default="WARN"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_or_create(self) -> SparkSession:
        """
        Return an existing ``SparkSession`` or create one if none exists.

        Returns
        -------
        SparkSession
            Configured and ready-to-use Spark session.
        """
        if self._spark is not None and not self._spark.sparkContext._jsc.sc().isStopped():
            logger.debug("Reusing existing SparkSession: %s", self._app_name)
            return self._spark

        logger.info("Creating SparkSession: app=%s  master=%s", self._app_name, self._master)

        builder = (
            SparkSession.builder.appName(self._app_name)
            .master(self._master)
            # --- Delta Lake extensions ---
            .config(
                SparkConfig.DELTA_EXTENSIONS,
                SparkConfig.DELTA_EXTENSION_CLASS,
            )
            .config(
                SparkConfig.DELTA_CATALOG,
                SparkConfig.DELTA_CATALOG_CLASS,
            )
            # --- Performance settings ---
            .config(SparkConfig.SHUFFLE_PARTITIONS, str(self._shuffle_partitions))
            .config(SparkConfig.AQE_ENABLED, str(self._aqe_enabled).lower())
        )

        self._spark = builder.getOrCreate()
        self._spark.sparkContext.setLogLevel(self._log_level)

        logger.info(
            "SparkSession created. Spark version: %s",
            self._spark.version,
        )
        return self._spark

    def stop(self) -> None:
        """
        Stop the underlying ``SparkSession`` and release resources.

        Safe to call even if the session was never created.
        """
        if self._spark is not None:
            logger.info("Stopping SparkSession: %s", self._app_name)
            self._spark.stop()
            self._spark = None

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> SparkSession:
        return self.get_or_create()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
