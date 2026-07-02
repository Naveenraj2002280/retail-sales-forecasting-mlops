"""
src/data_ingestion/__init__.py
================================
Package initialiser for the *data_ingestion* sub-package.

Exposes the primary public classes so that calling code can import cleanly::

    from src.data_ingestion import IngestionManager
    from src.data_ingestion import SparkSessionFactory
    from src.data_ingestion import CSVReader
"""

from src.data_ingestion.spark_session import SparkSessionFactory
from src.data_ingestion.csv_reader import CSVReader
from src.data_ingestion.schema_validator import SchemaValidator
from src.data_ingestion.data_quality import DataQualityChecker
from src.data_ingestion.data_cleaner import DataCleaner
from src.data_ingestion.delta_writer import DeltaWriter
from src.data_ingestion.bronze_loader import BronzeLoader
from src.data_ingestion.ingestion_pipeline import IngestionPipeline
from src.data_ingestion.ingestion_manager import IngestionManager

__all__ = [
    "SparkSessionFactory",
    "CSVReader",
    "SchemaValidator",
    "DataQualityChecker",
    "DataCleaner",
    "DeltaWriter",
    "BronzeLoader",
    "IngestionPipeline",
    "IngestionManager",
]
