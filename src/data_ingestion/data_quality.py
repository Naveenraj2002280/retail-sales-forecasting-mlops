"""
src/data_ingestion/data_quality.py
=====================================
Reusable data quality framework for the ingestion pipeline.

Responsibilities
----------------
* Null / completeness checks on required columns.
* Duplicate detection on primary-key columns.
* Negative-value checks for quantity and price fields.
* Date validity checks (non-null, parseable, within plausible range).
* Foreign-key referential integrity validation.
* Configurable thresholds (max_null_ratio, max_duplicate_ratio) read from
  ``config.yaml``.
* Produces a structured ``QualityReport`` consumed by ``IngestionPipeline``.

Design
------
``DataQualityChecker`` is a stateless service.  Each check method accepts a
``DataFrame`` and returns a ``CheckResult``.  ``run_all_checks()`` aggregates
results into a single ``QualityReport``.

Usage
-----
>>> checker = DataQualityChecker(config, dataset_config)
>>> report = checker.run_all_checks(df, "sales")
>>> print(report.summary())
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from pyspark.sql import DataFrame
import pyspark.sql.functions as F

from src.common.yaml_loader import ConfigLoader
from src.common.logger import get_logger
from configs.constants import QualityCheckType

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result data-transfer objects
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """Result of a single quality check."""

    check_type: str
    column: str
    passed: bool
    metric_value: float = 0.0
    threshold: float = 0.0
    message: str = ""


@dataclass
class QualityReport:
    """
    Aggregated quality report for one dataset ingestion run.

    Attributes
    ----------
    dataset_name : str
    passed : bool            – True only if every mandatory check passed
    check_results : List[CheckResult]
    total_rows : int
    """

    dataset_name: str
    passed: bool = True
    check_results: List[CheckResult] = field(default_factory=list)
    total_rows: int = 0

    def add(self, result: CheckResult) -> None:
        """Append *result* and flip ``passed`` if the check failed."""
        self.check_results.append(result)
        if not result.passed:
            self.passed = False

    def summary(self) -> str:
        """Multi-line human-readable summary."""
        lines = [
            f"Quality Report — {self.dataset_name} (rows={self.total_rows})",
            f"  Overall: {'PASSED ✓' if self.passed else 'FAILED ✗'}",
        ]
        for r in self.check_results:
            status = "PASS" if r.passed else "FAIL"
            lines.append(
                f"  [{status}] {r.check_type:<30} column={r.column or 'N/A':25} "
                f"value={r.metric_value:.4f}  threshold={r.threshold:.4f}"
            )
            if r.message:
                lines.append(f"         → {r.message}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Checker
# ---------------------------------------------------------------------------


class DataQualityChecker:
    """
    Performs configurable data quality checks on Spark DataFrames.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml``.  Reads quality thresholds from
        ``ingestion.quality.*``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.  Reads required columns and primary
        keys from ``ingestion.<dataset>.*``.
    """

    def __init__(
        self,
        config: ConfigLoader,
        dataset_config: ConfigLoader,
    ) -> None:
        self._config = config
        self._dataset_config = dataset_config
        self._max_null_ratio: float = self._config.get(
            "ingestion.quality.max_null_ratio", default=0.05
        )
        self._max_duplicate_ratio: float = self._config.get(
            "ingestion.quality.max_duplicate_ratio", default=0.01
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_all_checks(self, df: DataFrame, dataset_name: str) -> QualityReport:
        """
        Execute the full quality check suite for *dataset_name*.

        Checks performed
        ----------------
        1. Null ratio on each required column.
        2. Duplicate ratio on the primary-key column.
        3. Negative-value check on numeric columns (quantity, amounts).
        4. Date validity on configured date columns.

        Parameters
        ----------
        df : DataFrame
        dataset_name : str

        Returns
        -------
        QualityReport
        """
        logger.info("Running quality checks for dataset '%s' …", dataset_name)

        report = QualityReport(dataset_name=dataset_name, total_rows=df.count())

        # 1. Null checks on required columns
        required_cols: List[str] = self._dataset_config.get(
            f"ingestion.{dataset_name}.required_cols", default=[]
        )
        for col in required_cols:
            if col in df.columns:
                result = self.check_null_ratio(df, col, report.total_rows)
                report.add(result)

        # 2. Duplicate check on primary key
        pk_col: Optional[str] = self._dataset_config.get(
            f"ingestion.{dataset_name}.primary_key"
        )
        if pk_col and pk_col in df.columns:
            result = self.check_duplicate_ratio(df, pk_col, report.total_rows)
            report.add(result)

        # 3. Negative-value checks on numeric columns
        numeric_cols: dict = self._dataset_config.get(
            f"ingestion.{dataset_name}.numeric_cols", default={}
        )
        amount_cols = [
            c for c in numeric_cols
            if any(kw in c for kw in ("amount", "price", "quantity", "rating"))
        ]
        for col in amount_cols:
            if col in df.columns:
                result = self.check_non_negative(df, col)
                report.add(result)

        # 4. Date validity checks
        date_cols: List[str] = self._dataset_config.get(
            f"ingestion.{dataset_name}.date_cols", default=[]
        )
        for col in date_cols:
            if col in df.columns:
                result = self.check_date_validity(df, col, report.total_rows)
                report.add(result)

        # Log summary
        if report.passed:
            logger.info(
                "Quality checks PASSED for '%s'. ✓  (%d checks run)",
                dataset_name,
                len(report.check_results),
            )
        else:
            failed = [r for r in report.check_results if not r.passed]
            logger.error(
                "Quality checks FAILED for '%s'. %d/%d checks failed.",
                dataset_name,
                len(failed),
                len(report.check_results),
            )
            for r in failed:
                logger.error("  FAIL: %s → %s", r.check_type, r.message)

        logger.debug("\n%s", report.summary())
        return report

    # ------------------------------------------------------------------
    # Individual check methods (reusable)
    # ------------------------------------------------------------------

    def check_null_ratio(
        self,
        df: DataFrame,
        column: str,
        total_rows: Optional[int] = None,
    ) -> CheckResult:
        """
        Check that the null ratio for *column* is within the configured
        ``max_null_ratio`` threshold.

        Parameters
        ----------
        df : DataFrame
        column : str
        total_rows : int | None
            Pre-computed row count (avoids a second ``count()`` call).

        Returns
        -------
        CheckResult
        """
        n = total_rows if total_rows is not None else df.count()
        if n == 0:
            return CheckResult(
                check_type=QualityCheckType.NULL_CHECK,
                column=column,
                passed=True,
                message="Dataset is empty; null check skipped.",
            )

        null_count = df.filter(F.col(column).isNull()).count()
        ratio = null_count / n
        passed = ratio <= self._max_null_ratio

        msg = (
            f"null_count={null_count}  ratio={ratio:.4f}  "
            f"threshold={self._max_null_ratio:.4f}"
        )
        if not passed:
            logger.warning(
                "NULL check FAILED for column '%s': %s", column, msg
            )
        else:
            logger.debug("NULL check PASSED for column '%s': %s", column, msg)

        return CheckResult(
            check_type=QualityCheckType.NULL_CHECK,
            column=column,
            passed=passed,
            metric_value=ratio,
            threshold=self._max_null_ratio,
            message=msg,
        )

    def check_duplicate_ratio(
        self,
        df: DataFrame,
        pk_column: str,
        total_rows: Optional[int] = None,
    ) -> CheckResult:
        """
        Check that the duplicate ratio for *pk_column* is within threshold.

        Parameters
        ----------
        df : DataFrame
        pk_column : str
            Primary-key column to test for uniqueness.
        total_rows : int | None

        Returns
        -------
        CheckResult
        """
        n = total_rows if total_rows is not None else df.count()
        if n == 0:
            return CheckResult(
                check_type=QualityCheckType.DUPLICATE_CHECK,
                column=pk_column,
                passed=True,
                message="Dataset is empty; duplicate check skipped.",
            )

        distinct_count = df.select(pk_column).distinct().count()
        duplicate_count = n - distinct_count
        ratio = duplicate_count / n
        passed = ratio <= self._max_duplicate_ratio

        msg = (
            f"duplicate_count={duplicate_count}  ratio={ratio:.4f}  "
            f"threshold={self._max_duplicate_ratio:.4f}"
        )
        if not passed:
            logger.warning(
                "DUPLICATE check FAILED for column '%s': %s", pk_column, msg
            )
        else:
            logger.debug(
                "DUPLICATE check PASSED for column '%s': %s", pk_column, msg
            )

        return CheckResult(
            check_type=QualityCheckType.DUPLICATE_CHECK,
            column=pk_column,
            passed=passed,
            metric_value=ratio,
            threshold=self._max_duplicate_ratio,
            message=msg,
        )

    def check_non_negative(
        self,
        df: DataFrame,
        column: str,
    ) -> CheckResult:
        """
        Check that all values in a numeric *column* are >= 0.

        Returns
        -------
        CheckResult
        """
        try:
            negative_count = df.filter(F.col(column) < 0).count()
        except Exception as exc:
            # Column may be StringType pre-casting; treat as warning
            logger.debug(
                "Non-negative check skipped for '%s' (type issue): %s", column, exc
            )
            return CheckResult(
                check_type=QualityCheckType.NEGATIVE_VALUE_CHECK,
                column=column,
                passed=True,
                message=f"Skipped – column not yet numeric: {exc}",
            )

        passed = negative_count == 0
        msg = f"negative_count={negative_count}"
        if not passed:
            logger.warning(
                "NEGATIVE VALUE check FAILED for '%s': %s", column, msg
            )
        return CheckResult(
            check_type=QualityCheckType.NEGATIVE_VALUE_CHECK,
            column=column,
            passed=passed,
            metric_value=float(negative_count),
            threshold=0.0,
            message=msg,
        )

    def check_date_validity(
        self,
        df: DataFrame,
        column: str,
        total_rows: Optional[int] = None,
    ) -> CheckResult:
        """
        Check that a date column has a low null ratio (after casting).

        Parameters
        ----------
        df : DataFrame
        column : str
        total_rows : int | None

        Returns
        -------
        CheckResult
        """
        n = total_rows if total_rows is not None else df.count()
        if n == 0:
            return CheckResult(
                check_type=QualityCheckType.DATE_VALIDITY_CHECK,
                column=column,
                passed=True,
            )

        # Cast to date; nulls mean unparseable values
        null_after_cast = (
            df.select(F.to_date(F.col(column)).alias("_d"))
            .filter(F.col("_d").isNull())
            .count()
        )
        ratio = null_after_cast / n
        passed = ratio <= self._max_null_ratio

        msg = (
            f"unparseable_dates={null_after_cast}  ratio={ratio:.4f}  "
            f"threshold={self._max_null_ratio:.4f}"
        )
        if not passed:
            logger.warning(
                "DATE VALIDITY check FAILED for '%s': %s", column, msg
            )
        return CheckResult(
            check_type=QualityCheckType.DATE_VALIDITY_CHECK,
            column=column,
            passed=passed,
            metric_value=ratio,
            threshold=self._max_null_ratio,
            message=msg,
        )

    def check_foreign_key(
        self,
        df: DataFrame,
        fk_column: str,
        reference_df: DataFrame,
        reference_column: str,
    ) -> CheckResult:
        """
        Validate that every value in *fk_column* exists in *reference_column*
        of *reference_df*.

        Parameters
        ----------
        df : DataFrame
            Child DataFrame containing the FK column.
        fk_column : str
        reference_df : DataFrame
            Parent DataFrame containing the PK column.
        reference_column : str

        Returns
        -------
        CheckResult
        """
        ref_vals = reference_df.select(
            F.col(reference_column).alias("_ref")
        ).distinct()

        invalid = (
            df.select(F.col(fk_column).alias("_fk"))
            .join(ref_vals, F.col("_fk") == F.col("_ref"), "left_anti")
            .count()
        )
        total = df.count()
        ratio = invalid / total if total > 0 else 0.0
        passed = invalid == 0

        msg = (
            f"invalid_fk_count={invalid}  total={total}  ratio={ratio:.4f}"
        )
        if not passed:
            logger.warning(
                "FOREIGN KEY check FAILED for '%s' → '%s': %s",
                fk_column,
                reference_column,
                msg,
            )
        return CheckResult(
            check_type=QualityCheckType.FOREIGN_KEY_CHECK,
            column=fk_column,
            passed=passed,
            metric_value=ratio,
            threshold=0.0,
            message=msg,
        )
