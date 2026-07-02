"""
src/data_ingestion/schema_validator.py
========================================
Schema validation for Spark DataFrames in the ingestion pipeline.

Responsibilities
----------------
* Verify that required columns are present.
* Detect extra (unexpected) columns and log them as warnings.
* Validate data-type compatibility for declared columns.
* Return a structured validation report rather than failing silently.
* Raise ``SchemaValidationException`` on hard failures (missing required
  columns) so the pipeline can stop cleanly.

Design
------
``SchemaValidator`` is a stateless service class — it operates on the
DataFrame passed to ``validate()`` and produces a ``ValidationReport``.
This keeps it fully testable in isolation.

Usage
-----
>>> from src.data_ingestion.schema_validator import SchemaValidator
>>> validator = SchemaValidator(config, dataset_config)
>>> report = validator.validate(df, "products")
>>> if not report.passed:
...     raise SchemaValidationException(report.summary)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List

from pyspark.sql import DataFrame
from pyspark.sql.types import StructType, DataType

from src.common.yaml_loader import ConfigLoader
from src.common.logger import get_logger
from src.data_ingestion.exceptions import SchemaValidationException

logger: logging.Logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Data transfer object for validation results
# ---------------------------------------------------------------------------


@dataclass
class ValidationReport:
    """
    Structured result of a schema validation run.

    Attributes
    ----------
    dataset_name : str
    passed : bool
    missing_columns : List[str]   – in expected schema, missing from data
    extra_columns : List[str]     – in data, not in expected schema
    type_mismatches : Dict[str, tuple]  – {col: (expected, actual)}
    warnings : List[str]
    errors : List[str]
    """

    dataset_name: str
    passed: bool = True
    missing_columns: List[str] = field(default_factory=list)
    extra_columns: List[str] = field(default_factory=list)
    type_mismatches: Dict[str, tuple] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def summary(self) -> str:
        """One-line summary of the validation result."""
        if self.passed:
            return f"Schema validation PASSED for '{self.dataset_name}'."
        issues = []
        if self.missing_columns:
            issues.append(f"missing_cols={self.missing_columns}")
        if self.type_mismatches:
            issues.append(f"type_mismatches={list(self.type_mismatches.keys())}")
        return (
            f"Schema validation FAILED for '{self.dataset_name}': "
            + "; ".join(issues)
        )


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------


# Spark type families for loose compatibility checking
_NUMERIC_TYPES = {
    "IntegerType", "LongType", "ShortType", "ByteType",
    "FloatType", "DoubleType", "DecimalType",
}
_DATE_TYPES = {"DateType", "TimestampType"}
_STRING_TYPES = {"StringType"}


class SchemaValidator:
    """
    Validates a Spark DataFrame's schema against the expected definition.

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

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(
        self,
        df: DataFrame,
        dataset_name: str,
        expected_schema: StructType | None = None,
        raise_on_error: bool = True,
    ) -> ValidationReport:
        """
        Validate *df* against the schema for *dataset_name*.

        Parameters
        ----------
        df : DataFrame
            DataFrame to validate.
        dataset_name : str
            Logical dataset name (used to look up schema in dataset_config).
        expected_schema : StructType | None
            Explicit schema to validate against.  When ``None`` the DDL
            string from ``dataset_config.yaml`` is used.
        raise_on_error : bool
            When ``True`` (default), a hard failure raises
            ``SchemaValidationException``.  Set ``False`` to collect errors
            and return the report without raising.

        Returns
        -------
        ValidationReport
        """
        logger.info("Validating schema for dataset '%s' …", dataset_name)

        report = ValidationReport(dataset_name=dataset_name)
        actual_fields: Dict[str, DataType] = {
            f.name: f.dataType for f in df.schema.fields
        }

        if expected_schema is not None:
            self._compare_schemas(expected_schema, actual_fields, report)
        else:
            # Fall back to required-column check only
            self._check_required_columns(df, dataset_name, actual_fields, report)

        # Extra columns are warnings, not errors
        if expected_schema is not None:
            expected_names = {f.name for f in expected_schema.fields}
            extra = [c for c in actual_fields if c not in expected_names]
            if extra:
                report.extra_columns = extra
                report.warnings.append(
                    f"Extra columns not in schema: {extra}"
                )
                logger.warning(
                    "Dataset '%s' has %d extra column(s): %s",
                    dataset_name,
                    len(extra),
                    extra,
                )

        if report.passed:
            logger.info("Schema validation PASSED for '%s'. ✓", dataset_name)
        else:
            logger.error(report.summary)
            if raise_on_error:
                raise SchemaValidationException(
                    report.summary,
                    missing_columns=report.missing_columns,
                    extra_columns=report.extra_columns,
                    type_mismatches=report.type_mismatches,
                )

        return report

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compare_schemas(
        self,
        expected: StructType,
        actual: Dict[str, DataType],
        report: ValidationReport,
    ) -> None:
        """Compare expected schema fields against actual DataFrame fields."""
        for expected_field in expected.fields:
            col_name = expected_field.name
            expected_type = type(expected_field.dataType).__name__

            if col_name not in actual:
                # Only flag as error if the column is nullable=False
                if not expected_field.nullable:
                    report.missing_columns.append(col_name)
                    report.errors.append(
                        f"Required column '{col_name}' is missing."
                    )
                    report.passed = False
                else:
                    report.warnings.append(
                        f"Optional column '{col_name}' absent from data."
                    )
            else:
                actual_type = type(actual[col_name]).__name__
                if not self._types_compatible(expected_type, actual_type):
                    report.type_mismatches[col_name] = (expected_type, actual_type)
                    report.warnings.append(
                        f"Type mismatch for '{col_name}': "
                        f"expected={expected_type}, actual={actual_type}"
                    )
                    logger.warning(
                        "Type mismatch for column '%s' in '%s': "
                        "expected=%s actual=%s",
                        col_name,
                        report.dataset_name,
                        expected_type,
                        actual_type,
                    )

    def _check_required_columns(
        self,
        df: DataFrame,
        dataset_name: str,
        actual: Dict[str, DataType],
        report: ValidationReport,
    ) -> None:
        """Verify required columns from dataset_config.yaml are present."""
        required: List[str] = self._dataset_config.get(
            f"ingestion.{dataset_name}.required_cols", default=[]
        )
        for col in required:
            if col not in actual:
                report.missing_columns.append(col)
                report.errors.append(f"Required column '{col}' is missing.")
                report.passed = False

    @staticmethod
    def _types_compatible(expected_type: str, actual_type: str) -> bool:
        """
        Return ``True`` when *expected_type* and *actual_type* are considered
        compatible for ingestion purposes.

        Rules
        -----
        * Exact match → compatible.
        * StringType is always compatible (raw CSV reads produce strings).
        * Numeric families are cross-compatible within numeric types.
        * Date families are cross-compatible with each other.
        """
        if expected_type == actual_type:
            return True
        if actual_type in _STRING_TYPES:
            # Raw CSV data arrives as StringType; casting happens in cleaner
            return True
        if expected_type in _NUMERIC_TYPES and actual_type in _NUMERIC_TYPES:
            return True
        if expected_type in _DATE_TYPES and actual_type in _DATE_TYPES:
            return True
        return False
