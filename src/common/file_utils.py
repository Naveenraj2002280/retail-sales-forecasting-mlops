"""
src/common/file_utils.py
========================
Filesystem utility functions used across the entire project.

All path resolution is anchored at the project root so that the codebase can
be run from any working directory (e.g. a Databricks notebook, a CI runner,
or a local shell).  No paths are hardcoded; callers supply relative paths
that are resolved through ``resolve_path``.

Public API
----------
* ``get_project_root()``        – locate the repository root directory
* ``resolve_path(relative)``    – turn a config-supplied relative path into
                                   an absolute ``Path``
* ``ensure_directory(path)``    – create a directory tree if absent
* ``list_csv_files(directory)`` – enumerate CSV files in a directory
* ``save_dataframe_to_csv()``   – write a pandas DataFrame to CSV
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Project root resolution
# ---------------------------------------------------------------------------

def get_project_root() -> Path:
    """
    Return the absolute path of the repository root.

    Resolution strategy: walk up from this file's location until a directory
    that contains a ``configs/`` sub-directory is found.  If no such ancestor
    exists within five levels, fall back to the current working directory.

    Returns
    -------
    Path
        Absolute path to the repository root.
    """
    current = Path(__file__).resolve().parent
    for _ in range(6):
        if (current / "configs").is_dir():
            return current
        current = current.parent
    logger.warning(
        "Could not locate project root via 'configs/' directory; "
        "falling back to cwd: %s",
        Path.cwd(),
    )
    return Path.cwd()


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def resolve_path(relative_path: str | Path) -> Path:
    """
    Convert a project-relative path string into an absolute ``Path``.

    If *relative_path* is already absolute it is returned unchanged.

    Parameters
    ----------
    relative_path : str | Path
        A path relative to the repository root (e.g. ``"data/raw"``).

    Returns
    -------
    Path
        Absolute path.

    Examples
    --------
    >>> resolve_path("data/raw")
    PosixPath('/workspace/retail-sales-forecasting-mlops/data/raw')
    """
    path = Path(relative_path)
    if path.is_absolute():
        return path
    return get_project_root() / path


def ensure_directory(path: str | Path) -> Path:
    """
    Create *path* as a directory (including all parents) if it does not
    already exist.

    Parameters
    ----------
    path : str | Path
        Directory to create.  May be relative (resolved via project root) or
        absolute.

    Returns
    -------
    Path
        The resolved, now-existing directory path.

    Raises
    ------
    OSError
        If the path exists as a file rather than a directory.
    """
    resolved = resolve_path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    logger.debug("Directory ensured: %s", resolved)
    return resolved


def list_csv_files(directory: str | Path) -> List[Path]:
    """
    Return a sorted list of all ``.csv`` files directly inside *directory*.

    Parameters
    ----------
    directory : str | Path
        Directory to scan (relative paths are resolved via project root).

    Returns
    -------
    List[Path]
        Sorted list of absolute paths to CSV files.  Returns an empty list
        if the directory does not exist.
    """
    resolved = resolve_path(directory)
    if not resolved.is_dir():
        logger.warning("Directory does not exist: %s", resolved)
        return []
    files = sorted(resolved.glob("*.csv"))
    logger.debug("Found %d CSV file(s) in %s.", len(files), resolved)
    return files


# ---------------------------------------------------------------------------
# DataFrame I/O
# ---------------------------------------------------------------------------

def save_dataframe_to_csv(
    df: pd.DataFrame,
    output_dir: str | Path,
    filename: str,
    delimiter: str = ",",
    encoding: str = "utf-8",
    index: bool = False,
) -> Path:
    """
    Persist a :class:`pandas.DataFrame` to a CSV file.

    Parameters
    ----------
    df : pd.DataFrame
        The data to write.
    output_dir : str | Path
        Destination directory (created automatically if absent).
    filename : str
        Target file name, e.g. ``"products.csv"``.
    delimiter : str
        Field separator (default ``","``).
    encoding : str
        File encoding (default ``"utf-8"``).
    index : bool
        Whether to write the DataFrame index (default ``False``).

    Returns
    -------
    Path
        Absolute path of the written file.

    Raises
    ------
    ValueError
        If *df* is ``None`` or empty.
    IOError
        On any filesystem write error.
    """
    if df is None or df.empty:
        raise ValueError("Cannot save an empty or None DataFrame.")

    dir_path = ensure_directory(output_dir)
    file_path = dir_path / filename

    logger.info(
        "Saving %d rows × %d cols → %s",
        len(df),
        len(df.columns),
        file_path,
    )
    try:
        df.to_csv(file_path, sep=delimiter, encoding=encoding, index=index)
        logger.info("File saved successfully: %s", file_path)
    except IOError as exc:
        logger.error("Failed to save file %s: %s", file_path, exc)
        raise

    return file_path
