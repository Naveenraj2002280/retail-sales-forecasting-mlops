"""
src/data_ingestion/ingestion_manager.py
=========================================
Top-level orchestrator for the full data ingestion pipeline.

``IngestionManager`` iterates over all configured datasets, runs each through
``IngestionPipeline``, accumulates results, prints a summary, and returns a
structured exit status that ``scripts/run_ingestion.py`` uses to set its exit
code.

This class mirrors the role that the main script plays in
``feature/data-generation``: it owns the Spark session lifecycle, drives the
ordered dataset loop, and is the single place that decides what constitutes a
fatal failure.

Usage
-----
>>> manager = IngestionManager(config, dataset_config)
>>> success = manager.run()
>>> sys.exit(0 if success else 1)
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List

from src.common.yaml_loader import ConfigLoader
from src.common.logger import get_logger
from src.data_ingestion.spark_session import SparkSessionFactory
from src.data_ingestion.ingestion_pipeline import IngestionPipeline, PipelineResult
from configs.constants import IngestionStatus

logger: logging.Logger = get_logger(__name__)


class IngestionManager:
    """
    Orchestrates the full multi-dataset data ingestion run.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.
    """

    def __init__(
        self,
        config: ConfigLoader,
        dataset_config: ConfigLoader,
    ) -> None:
        self._config = config
        self._dataset_config = dataset_config
        self._spark_factory = SparkSessionFactory(config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, datasets: List[str] | None = None) -> bool:
        """
        Run the ingestion pipeline for every configured dataset.

        Parameters
        ----------
        datasets : list[str] | None
            Explicit list of dataset names to ingest.  When ``None`` the
            manager reads the ordered list from ``ingestion.datasets`` in
            ``config.yaml``.

        Returns
        -------
        bool
            ``True`` if all datasets ingested successfully; ``False`` if
            one or more datasets failed.
        """
        datasets_to_run: List[str] = datasets or self._config.get(
            "ingestion.datasets",
            default=[
                "products", "stores", "customers", "suppliers",
                "holidays", "promotions", "sales", "inventory",
            ],
        )

        logger.info("=" * 70)
        logger.info(
            "Retail Sales Forecasting – Data Ingestion Pipeline"
        )
        logger.info(
            "Datasets to ingest (%d): %s",
            len(datasets_to_run),
            ", ".join(datasets_to_run),
        )
        logger.info("=" * 70)

        overall_start = time.perf_counter()
        results: Dict[str, PipelineResult] = {}

        spark = self._spark_factory.get_or_create()
        pipeline = IngestionPipeline(spark, self._config, self._dataset_config)

        for dataset_name in datasets_to_run:
            result = pipeline.run(dataset_name)
            results[dataset_name] = result

        total_elapsed = time.perf_counter() - overall_start

        self._print_summary(results, total_elapsed)

        all_passed = all(r.succeeded for r in results.values())
        return all_passed

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _print_summary(
        self,
        results: Dict[str, PipelineResult],
        total_elapsed: float,
    ) -> None:
        """Log the final pipeline summary table."""
        logger.info("")
        logger.info("=" * 70)
        logger.info("DATA INGESTION PIPELINE SUMMARY")
        logger.info("=" * 70)
        logger.info(
            "  %-20s  %-18s  %12s  %8s",
            "Dataset",
            "Status",
            "Rows",
            "Time(s)",
        )
        logger.info("  " + "-" * 66)

        for name, result in results.items():
            icon = "✓" if result.succeeded else "✗"
            logger.info(
                "  %-20s  %-16s  %12d  %8.2f  %s",
                name,
                result.status,
                result.rows_ingested,
                result.elapsed_seconds,
                icon,
            )
            if result.error_message:
                logger.info(
                    "    ERROR: %s", result.error_message[:120]
                )

        logger.info("  " + "-" * 66)
        logger.info(
            "  Total pipeline time: %.2f seconds", total_elapsed
        )

        failed = [n for n, r in results.items() if not r.succeeded]
        if not failed:
            logger.info("  Overall result: ALL PASSED ✓")
        else:
            logger.warning(
                "  Overall result: %d FAILED — %s",
                len(failed),
                ", ".join(failed),
            )
        logger.info("=" * 70)
