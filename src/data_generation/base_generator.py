"""
src/data_generation/base_generator.py
======================================
Abstract base class for all dataset generators.

Every concrete generator (ProductGenerator, StoreGenerator, …) inherits from
``BaseGenerator``, which enforces a consistent three-step lifecycle:

    1. ``generate()``  – produce and return a :class:`pandas.DataFrame`
    2. ``validate()``  – run data-quality checks; raise on critical failures
    3. ``save()``      – persist the DataFrame to CSV via shared file utilities

The base class also wires up:
* Shared configuration access via :class:`~src.common.yaml_loader.ConfigLoader`
* A named logger scoped to the concrete subclass
* A seeded :class:`numpy.random.Generator` for reproducibility

Design note
-----------
Generators are *stateful* – calling ``generate()`` populates ``self._df``.
``validate()`` and ``save()`` must be called *after* ``generate()``.
The main execution script calls all three in order for each generator.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.common.yaml_loader import ConfigLoader
from src.common.file_utils import save_dataframe_to_csv, resolve_path


class BaseGenerator(ABC):
    """
    Abstract base for all synthetic dataset generators.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml`` accessor.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml`` accessor.
    """

    def __init__(
        self,
        config: ConfigLoader,
        dataset_config: ConfigLoader,
    ) -> None:
        self._config = config
        self._dataset_config = dataset_config

        # Named logger – subclasses get their own logger automatically
        self._logger: logging.Logger = logging.getLogger(
            f"{self.__class__.__module__}.{self.__class__.__name__}"
        )

        # Seeded random generator for reproducibility
        seed: int = self._config.get("random_seed", default=42)
        self._rng: np.random.Generator = np.random.default_rng(seed)

        # DataFrame is populated by generate()
        self._df: Optional[pd.DataFrame] = None

        # CSV export settings from config
        self._delimiter: str = self._config.get("csv.delimiter", default=",")
        self._encoding: str = self._config.get("csv.encoding", default="utf-8")
        self._csv_index: bool = self._config.get("csv.index", default=False)

        # Output directory from config
        self._raw_data_dir: str = self._config.get(
            "paths.raw_data_dir", default="data/raw"
        )

    # ------------------------------------------------------------------
    # Abstract interface – every subclass must implement these
    # ------------------------------------------------------------------

    @abstractmethod
    def generate(self) -> pd.DataFrame:
        """
        Generate the synthetic dataset.

        Returns
        -------
        pd.DataFrame
            The generated dataset.  Also stored internally as ``self._df``.
        """

    @abstractmethod
    def validate(self) -> bool:
        """
        Validate the generated dataset.

        Returns
        -------
        bool
            ``True`` if all checks pass; ``False`` if non-critical issues were
            found (critical issues should raise an exception instead).

        Raises
        ------
        ValueError
            On critical validation failures that must block downstream use.
        """

    @abstractmethod
    def save(self) -> Path:
        """
        Persist the dataset to CSV in the configured raw-data directory.

        Returns
        -------
        Path
            Absolute path of the written file.
        """

    # ------------------------------------------------------------------
    # Shared helpers available to all subclasses
    # ------------------------------------------------------------------

    def _assert_generated(self) -> None:
        """Raise if ``generate()`` has not been called yet."""
        if self._df is None or self._df.empty:
            raise RuntimeError(
                f"{self.__class__.__name__}: call generate() before "
                "validate() or save()."
            )

    def _check_no_duplicates(self, column: str) -> bool:
        """
        Check that *column* contains no duplicate values.

        Parameters
        ----------
        column : str
            Column name to inspect.

        Returns
        -------
        bool
            ``True`` when no duplicates are found.
        """
        assert self._df is not None
        duplicates = self._df[column].duplicated().sum()
        if duplicates > 0:
            self._logger.error(
                "Duplicate values found in column '%s': %d duplicate(s).",
                column,
                duplicates,
            )
            return False
        self._logger.debug("No duplicates in column '%s'. ✓", column)
        return True

    def _check_no_nulls(self, columns: list[str]) -> bool:
        """
        Check that none of the specified columns contain null values.

        Parameters
        ----------
        columns : list[str]
            Column names to inspect.

        Returns
        -------
        bool
            ``True`` when no nulls are found across all specified columns.
        """
        assert self._df is not None
        passed = True
        for col in columns:
            null_count = self._df[col].isnull().sum()
            if null_count > 0:
                self._logger.error(
                    "Null values found in column '%s': %d null(s).",
                    col,
                    null_count,
                )
                passed = False
            else:
                self._logger.debug("No nulls in column '%s'. ✓", col)
        return passed

    def _check_positive_values(self, column: str) -> bool:
        """
        Check that all values in *column* are strictly positive (> 0).

        Parameters
        ----------
        column : str
            Numeric column name.

        Returns
        -------
        bool
            ``True`` when all values are > 0.
        """
        assert self._df is not None
        non_positive = (self._df[column] <= 0).sum()
        if non_positive > 0:
            self._logger.error(
                "Non-positive values in column '%s': %d row(s).",
                column,
                non_positive,
            )
            return False
        self._logger.debug("All values in '%s' are positive. ✓", column)
        return True

    def _check_non_negative_values(self, column: str) -> bool:
        """
        Check that all values in *column* are non-negative (>= 0).

        Parameters
        ----------
        column : str
            Numeric column name.

        Returns
        -------
        bool
            ``True`` when all values are >= 0.
        """
        assert self._df is not None
        negative = (self._df[column] < 0).sum()
        if negative > 0:
            self._logger.error(
                "Negative values in column '%s': %d row(s).",
                column,
                negative,
            )
            return False
        self._logger.debug("No negative values in '%s'. ✓", column)
        return True

    def _check_foreign_key(
        self, fk_column: str, reference_ids: pd.Series
    ) -> bool:
        """
        Check that every value in *fk_column* exists in *reference_ids*.

        Parameters
        ----------
        fk_column : str
            Foreign-key column in ``self._df``.
        reference_ids : pd.Series
            Valid primary-key values from the referenced dataset.

        Returns
        -------
        bool
            ``True`` when all foreign-key values are valid.
        """
        assert self._df is not None
        invalid = ~self._df[fk_column].isin(reference_ids)
        invalid_count = invalid.sum()
        if invalid_count > 0:
            self._logger.error(
                "Invalid foreign-key values in column '%s': %d row(s).",
                fk_column,
                invalid_count,
            )
            return False
        self._logger.debug(
            "Foreign-key constraint on '%s' satisfied. ✓", fk_column
        )
        return True

    def _save_to_csv(self, filename: str) -> Path:
        """
        Write ``self._df`` to ``<raw_data_dir>/<filename>``.

        Parameters
        ----------
        filename : str
            Target file name (e.g. ``"products.csv"``).

        Returns
        -------
        Path
            Absolute path of the written file.
        """
        self._assert_generated()
        assert self._df is not None
        return save_dataframe_to_csv(
            df=self._df,
            output_dir=self._raw_data_dir,
            filename=filename,
            delimiter=self._delimiter,
            encoding=self._encoding,
            index=self._csv_index,
        )

    @property
    def dataframe(self) -> Optional[pd.DataFrame]:
        """The most recently generated DataFrame, or ``None`` if not yet generated."""
        return self._df

    def __repr__(self) -> str:
        rows = len(self._df) if self._df is not None else 0
        return f"{self.__class__.__name__}(rows={rows})"
