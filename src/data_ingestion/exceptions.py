"""
src/data_ingestion/exceptions.py
==================================
Custom exception hierarchy for the data ingestion pipeline.

Using typed exceptions instead of bare ``RuntimeError`` / ``ValueError``
gives callers the ability to handle specific failure modes gracefully and
produces cleaner logs.

Hierarchy
---------
IngestionException (base)
├── DataSourceNotFoundException   – source CSV / path does not exist
├── EmptyDatasetException         – dataset loaded zero rows
├── SchemaValidationException     – schema mismatch / missing columns
├── DataQualityException          – quality threshold breached
├── DeltaWriteException           – error persisting to Delta table
└── SparkSessionException         – Spark session creation / operation error
"""

from __future__ import annotations


class IngestionException(Exception):
    """Base class for all data ingestion exceptions."""


class DataSourceNotFoundException(IngestionException):
    """Raised when a required source CSV file is not found on disk."""


class EmptyDatasetException(IngestionException):
    """Raised when a CSV loads successfully but contains zero data rows."""


class SchemaValidationException(IngestionException):
    """
    Raised when the loaded DataFrame does not conform to the expected schema.

    Parameters
    ----------
    message : str
        Human-readable description of the mismatch.
    missing_columns : list[str]
        Columns present in the expected schema but absent from the data.
    extra_columns : list[str]
        Columns present in the data but not expected by the schema.
    type_mismatches : dict[str, tuple[str, str]]
        Column → (expected_type, actual_type) for type mismatches.
    """

    def __init__(
        self,
        message: str,
        missing_columns: list[str] | None = None,
        extra_columns: list[str] | None = None,
        type_mismatches: dict[str, tuple[str, str]] | None = None,
    ) -> None:
        super().__init__(message)
        self.missing_columns: list[str] = missing_columns or []
        self.extra_columns: list[str] = extra_columns or []
        self.type_mismatches: dict[str, tuple[str, str]] = type_mismatches or {}


class DataQualityException(IngestionException):
    """
    Raised when a dataset fails a mandatory quality threshold.

    Parameters
    ----------
    message : str
        Description of the quality failure.
    check_type : str
        The category of quality check that failed (see ``QualityCheckType``).
    dataset_name : str
        The dataset that triggered the failure.
    details : dict
        Additional diagnostic context (counts, ratios, etc.).
    """

    def __init__(
        self,
        message: str,
        check_type: str = "",
        dataset_name: str = "",
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.check_type = check_type
        self.dataset_name = dataset_name
        self.details: dict = details or {}


class DeltaWriteException(IngestionException):
    """Raised when writing a DataFrame to a Delta table fails."""


class SparkSessionException(IngestionException):
    """Raised when creating or using a SparkSession fails."""
