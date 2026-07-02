"""
src/data_ingestion/ingestion_pipeline.py
==========================================
Single-dataset ingestion pipeline.

Orchestrates the end-to-end flow for one dataset:

    CSV Read → Schema Validation → Data Quality → Cleaning → Delta Write

Each step is handled by a dedicated service class so responsibilities
remain cleanly separated.  ``IngestionPipeline`` is intentionally a
thin coordinator — it adds no business logic of its own.

Lifecycle events logged
-----------------------
* Pipeline Start
* Dataset Loaded
* Schema Validated
* Data Quality Passed / Failed
* Cleaning Completed
* Bronze Table Written
* Pipeline Completed

Usage
-----
>>> pipeline = IngestionPipeline(spark, config, dataset_config)
>>> result = pipeline.run("products")
>>> print(result.status)
'SUCCESS'
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from pyspark.sql import SparkSession, DataFrame

from src.common.yaml_loader import ConfigLoader
from src.common.logger import get_logger
from src.data_ingestion.csv_reader import CSVReader
from src.data_ingestion.schema_validator import SchemaValidator, ValidationReport
from src.data_ingestion.data_quality import DataQualityChecker, QualityReport
from src.data_ingestion.data_cleaner import DataCleaner
from src.data_ingestion.delta_writer import DeltaWriter
from src.data_ingestion.exceptions import (
    DataSourceNotFoundException,
    EmptyDatasetException,
    SchemaValidationException,
    DataQualityException,
    DeltaWriteException,
    IngestionException,
)
from configs.constants import IngestionStatus

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result DTO
# ---------------------------------------------------------------------------


@dataclass
class PipelineResult:
    """
    Result of a single-dataset ingestion run.

    Attributes
    ----------
    dataset_name : str
    status : str           – ``IngestionStatus`` constant
    rows_ingested : int
    bronze_path : str
    elapsed_seconds : float
    schema_report : ValidationReport | None
    quality_report : QualityReport | None
    error_message : str
    """

    dataset_name: str
    status: str = IngestionStatus.FAILED
    rows_ingested: int = 0
    bronze_path: str = ""
    elapsed_seconds: float = 0.0
    schema_report: Optional[ValidationReport] = None
    quality_report: Optional[QualityReport] = None
    error_message: str = ""

    @property
    def succeeded(self) -> bool:
        return self.status == IngestionStatus.SUCCESS


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class IngestionPipeline:
    """
    Orchestrates the full ingestion flow for a single dataset.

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

        # Services – injected here so each can be mocked in tests
        self._reader = CSVReader(spark, config, dataset_config)
        self._schema_validator = SchemaValidator(config, dataset_config)
        self._quality_checker = DataQualityChecker(config, dataset_config)
        self._cleaner = DataCleaner(config, dataset_config)
        self._writer = DeltaWriter(spark, config, dataset_config)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, dataset_name: str) -> PipelineResult:
        """
        Execute the full ingestion pipeline for *dataset_name*.

        Parameters
        ----------
        dataset_name : str
            Logical dataset name (e.g. ``"products"``).

        Returns
        -------
        PipelineResult
        """
        result = PipelineResult(dataset_name=dataset_name)
        start = time.perf_counter()

        logger.info(
            "=" * 60
        )
        logger.info(
            "Pipeline START: dataset=%s", dataset_name
        )

        try:
            # ── Step 1: Read CSV ──────────────────────────────────────
            raw_df: DataFrame = self._reader.read(dataset_name)
            logger.info(
                "Dataset loaded: dataset=%s  rows=%d  columns=%d",
                dataset_name,
                raw_df.count(),
                len(raw_df.columns),
            )

            # ── Step 2: Schema validation ─────────────────────────────
            schema_report = self._schema_validator.validate(
                raw_df, dataset_name, raise_on_error=True
            )
            result.schema_report = schema_report
            logger.info(
                "Schema validated: dataset=%s  %s",
                dataset_name,
                schema_report.summary,
            )

            # ── Step 3: Quality checks ────────────────────────────────
            quality_report = self._quality_checker.run_all_checks(
                raw_df, dataset_name
            )
            result.quality_report = quality_report

            if not quality_report.passed:
                logger.warning(
                    "Quality checks failed for '%s'. Proceeding with "
                    "cleaned data (non-blocking).",
                    dataset_name,
                )

            # ── Step 4: Cleaning ──────────────────────────────────────
            clean_df: DataFrame = self._cleaner.clean(raw_df, dataset_name)
            logger.info(
                "Cleaning completed: dataset=%s  rows=%d",
                dataset_name,
                clean_df.count(),
            )

            # ── Step 5: Write to Bronze (Delta) ───────────────────────
            bronze_path = self._writer.write(clean_df, dataset_name)
            result.bronze_path = bronze_path
            result.rows_ingested = clean_df.count()
            result.status = IngestionStatus.SUCCESS

            logger.info(
                "Bronze table written: dataset=%s  path=%s ✓",
                dataset_name,
                bronze_path,
            )

        except DataSourceNotFoundException as exc:
            result.error_message = str(exc)
            result.status = IngestionStatus.FAILED
            logger.error(
                "Pipeline FAILED [source not found]: %s — %s",
                dataset_name,
                exc,
            )

        except EmptyDatasetException as exc:
            result.error_message = str(exc)
            result.status = IngestionStatus.FAILED
            logger.error(
                "Pipeline FAILED [empty dataset]: %s — %s", dataset_name, exc
            )

        except SchemaValidationException as exc:
            result.error_message = str(exc)
            result.status = IngestionStatus.SCHEMA_MISMATCH
            logger.error(
                "Pipeline FAILED [schema mismatch]: %s — %s", dataset_name, exc
            )

        except DeltaWriteException as exc:
            result.error_message = str(exc)
            result.status = IngestionStatus.FAILED
            logger.error(
                "Pipeline FAILED [delta write error]: %s — %s", dataset_name, exc
            )

        except IngestionException as exc:
            result.error_message = str(exc)
            result.status = IngestionStatus.FAILED
            logger.error(
                "Pipeline FAILED [ingestion error]: %s — %s", dataset_name, exc
            )

        except Exception as exc:
            result.error_message = str(exc)
            result.status = IngestionStatus.FAILED
            logger.exception(
                "Pipeline FAILED [unexpected error]: %s — %s", dataset_name, exc
            )

        finally:
            result.elapsed_seconds = time.perf_counter() - start
            logger.info(
                "Pipeline %s: dataset=%s  status=%s  rows=%d  "
                "elapsed=%.2fs",
                "COMPLETED" if result.succeeded else "FAILED",
                dataset_name,
                result.status,
                result.rows_ingested,
                result.elapsed_seconds,
            )
            logger.info("=" * 60)

        return result
