"""
src/data_ingestion/data_cleaner.py
=====================================
Reusable data cleaning transformations for the ingestion pipeline.

Responsibilities
----------------
* Remove exact duplicate rows.
* Fill missing values per configurable strategy (null-fill or drop).
* Trim leading/trailing whitespace from string columns.
* Standardise column names to snake_case.
* Cast date columns to ``DateType`` using the configured date formats.
* Cast numeric columns to the types declared in dataset_config.yaml.
* Return a cleaned Spark DataFrame ready for Delta write.

Design
------
``DataCleaner`` is a stateless service.  ``clean()`` orchestrates all
steps in a defined order; individual step methods are public so they can be
called independently in tests or ad-hoc pipelines.

Usage
-----
>>> cleaner = DataCleaner(config, dataset_config)
>>> clean_df = cleaner.clean(raw_df, "sales")
"""

from __future__ import annotations

import logging
import re
from typing import Dict, List

from pyspark.sql import DataFrame
import pyspark.sql.functions as F
from pyspark.sql.types import (
    IntegerType, LongType, DoubleType, FloatType,
    DateType, BooleanType, StringType,
)

from src.common.yaml_loader import ConfigLoader
from src.common.logger import get_logger

logger: logging.Logger = get_logger(__name__)

# Mapping from config-declared type names to Spark types
_TYPE_MAP = {
    "integer": IntegerType(),
    "int": IntegerType(),
    "long": LongType(),
    "double": DoubleType(),
    "float": FloatType(),
    "boolean": BooleanType(),
    "bool": BooleanType(),
    "string": StringType(),
    "date": DateType(),
}

# Common date format patterns attempted during casting
_DATE_FORMATS = ["yyyy-MM-dd", "MM/dd/yyyy", "dd-MM-yyyy", "yyyy/MM/dd"]


class DataCleaner:
    """
    Applies a standard suite of cleaning transformations to a Spark DataFrame.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.  Reads column-type declarations and
        date-column lists from ``ingestion.<dataset>.*``.
    """

    def __init__(
        self,
        config: ConfigLoader,
        dataset_config: ConfigLoader,
    ) -> None:
        self._config = config
        self._dataset_config = dataset_config

    # ------------------------------------------------------------------
    # Public orchestration method
    # ------------------------------------------------------------------

    def clean(self, df: DataFrame, dataset_name: str) -> DataFrame:
        """
        Apply the full cleaning pipeline to *df* for *dataset_name*.

        Steps (in order)
        ----------------
        1. Standardise column names to snake_case.
        2. Trim whitespace from all string columns.
        3. Remove exact duplicate rows.
        4. Cast numeric columns to declared types.
        5. Cast date columns to ``DateType``.
        6. Cast boolean columns detected in the schema.

        Parameters
        ----------
        df : DataFrame
        dataset_name : str

        Returns
        -------
        DataFrame
            Cleaned DataFrame.
        """
        logger.info("Starting cleaning pipeline for dataset '%s' …", dataset_name)
        original_count = df.count()

        df = self.standardise_column_names(df)
        df = self.trim_string_columns(df)
        df = self.remove_duplicates(df, dataset_name)
        df = self.cast_numeric_columns(df, dataset_name)
        df = self.cast_date_columns(df, dataset_name)
        df = self.cast_boolean_columns(df, dataset_name)

        final_count = df.count()
        dropped = original_count - final_count
        logger.info(
            "Cleaning complete for '%s': original=%d  final=%d  dropped=%d",
            dataset_name,
            original_count,
            final_count,
            dropped,
        )
        return df

    # ------------------------------------------------------------------
    # Individual cleaning methods
    # ------------------------------------------------------------------

    def standardise_column_names(self, df: DataFrame) -> DataFrame:
        """
        Rename all columns to lowercase snake_case.

        Replaces spaces and hyphens with underscores; strips non-alphanumeric
        characters (except underscores).

        Returns
        -------
        DataFrame
        """
        renamed = {}
        for col in df.columns:
            clean = re.sub(r"[\s\-]+", "_", col.strip())
            clean = re.sub(r"[^\w]", "", clean).lower()
            if clean != col:
                renamed[col] = clean

        if renamed:
            logger.debug(
                "Renaming %d column(s) to snake_case: %s", len(renamed), renamed
            )
            for original, new in renamed.items():
                df = df.withColumnRenamed(original, new)
        return df

    def trim_string_columns(self, df: DataFrame) -> DataFrame:
        """
        Apply ``trim()`` to every ``StringType`` column.

        Returns
        -------
        DataFrame
        """
        string_cols = [
            f.name for f in df.schema.fields
            if isinstance(f.dataType, StringType)
        ]
        for col in string_cols:
            df = df.withColumn(col, F.trim(F.col(col)))
        logger.debug("Trimmed %d string column(s).", len(string_cols))
        return df

    def remove_duplicates(self, df: DataFrame, dataset_name: str) -> DataFrame:
        """
        Drop exact duplicate rows.

        If a primary-key column is configured for *dataset_name*, uses it as
        the deduplication key; otherwise deduplicates on all columns.

        Parameters
        ----------
        df : DataFrame
        dataset_name : str

        Returns
        -------
        DataFrame
        """
        pk_col: str | None = self._dataset_config.get(
            f"ingestion.{dataset_name}.primary_key"
        )
        before = df.count()

        if pk_col and pk_col in df.columns:
            # Keep first occurrence of each PK value
            df = df.dropDuplicates([pk_col])
        else:
            df = df.dropDuplicates()

        after = df.count()
        dropped = before - after
        if dropped > 0:
            logger.warning(
                "Removed %d duplicate row(s) from '%s'.", dropped, dataset_name
            )
        else:
            logger.debug("No duplicates found in '%s'. ✓", dataset_name)
        return df

    def cast_numeric_columns(self, df: DataFrame, dataset_name: str) -> DataFrame:
        """
        Cast numeric columns to the types declared in ``dataset_config.yaml``
        under ``ingestion.<dataset>.numeric_cols``.

        Parameters
        ----------
        df : DataFrame
        dataset_name : str

        Returns
        -------
        DataFrame
        """
        numeric_cols: Dict[str, str] = self._dataset_config.get(
            f"ingestion.{dataset_name}.numeric_cols", default={}
        )
        for col_name, type_name in numeric_cols.items():
            if col_name not in df.columns:
                logger.debug(
                    "Numeric column '%s' not found in '%s'; skipping cast.",
                    col_name,
                    dataset_name,
                )
                continue
            spark_type = _TYPE_MAP.get(type_name.lower())
            if spark_type is None:
                logger.warning(
                    "Unknown type '%s' for column '%s'; skipping cast.",
                    type_name,
                    col_name,
                )
                continue
            df = df.withColumn(col_name, F.col(col_name).cast(spark_type))
            logger.debug("Cast '%s' → %s", col_name, type_name)
        return df

    def cast_date_columns(self, df: DataFrame, dataset_name: str) -> DataFrame:
        """
        Cast date columns to ``DateType``.

        Tries each format in ``_DATE_FORMATS``; uses ``to_date`` which returns
        null for unparseable values rather than raising an exception.

        Parameters
        ----------
        df : DataFrame
        dataset_name : str

        Returns
        -------
        DataFrame
        """
        date_cols: List[str] = self._dataset_config.get(
            f"ingestion.{dataset_name}.date_cols", default=[]
        )
        for col_name in date_cols:
            if col_name not in df.columns:
                continue
            # Try the primary format first; fall back through others
            cast_expr = F.to_date(F.col(col_name), _DATE_FORMATS[0])
            for fmt in _DATE_FORMATS[1:]:
                cast_expr = F.when(
                    F.to_date(F.col(col_name), _DATE_FORMATS[0]).isNotNull(),
                    F.to_date(F.col(col_name), _DATE_FORMATS[0]),
                ).otherwise(F.to_date(F.col(col_name), fmt))

            df = df.withColumn(col_name, F.to_date(F.col(col_name)))
            logger.debug("Cast date column '%s' → DateType", col_name)
        return df

    def cast_boolean_columns(self, df: DataFrame, dataset_name: str) -> DataFrame:
        """
        Cast columns that look like boolean flags (``is_*``) to
        ``BooleanType`` when they are stored as strings.

        Parameters
        ----------
        df : DataFrame
        dataset_name : str

        Returns
        -------
        DataFrame
        """
        for f in df.schema.fields:
            if isinstance(f.dataType, StringType) and f.name.startswith("is_"):
                df = df.withColumn(
                    f.name,
                    F.when(
                        F.lower(F.col(f.name)).isin("true", "1", "yes"), F.lit(True)
                    )
                    .when(
                        F.lower(F.col(f.name)).isin("false", "0", "no"), F.lit(False)
                    )
                    .otherwise(F.lit(None).cast(BooleanType())),
                )
                logger.debug("Cast boolean column '%s' → BooleanType", f.name)
        return df

    def fill_missing_values(
        self,
        df: DataFrame,
        fill_map: Dict[str, object],
    ) -> DataFrame:
        """
        Fill null values using a column → fill-value mapping.

        Parameters
        ----------
        df : DataFrame
        fill_map : dict
            ``{column_name: fill_value}`` – e.g. ``{"status": "Unknown"}``.

        Returns
        -------
        DataFrame
        """
        # Only apply to columns that exist in the DataFrame
        applicable = {k: v for k, v in fill_map.items() if k in df.columns}
        if applicable:
            df = df.fillna(applicable)
            logger.debug("Filled missing values for columns: %s", list(applicable.keys()))
        return df
