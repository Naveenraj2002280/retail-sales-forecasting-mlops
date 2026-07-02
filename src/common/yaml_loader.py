"""
src/common/yaml_loader.py
=========================
Centralised YAML configuration loader.

Provides two public surfaces:

1. ``load_config(path)``  – convenience function that returns a ``ConfigLoader``
   instance pre-loaded from *path*.
2. ``ConfigLoader``       – class that wraps a parsed YAML document and exposes
   dot-notation access via ``get(key_path, default)``.

Design goals
------------
* Single responsibility: load, parse, and surface YAML config.
* No hardcoded paths – callers always supply the file path explicitly.
* Dot-notation key access (``"data_generation.num_stores"``) avoids deep
  nested dict lookups in calling code.
* Thread-safe for read access (no mutable shared state after construction).

Usage
-----
>>> from src.common.yaml_loader import load_config
>>> cfg = load_config("configs/config.yaml")
>>> cfg.get("data_generation.num_stores", default=50)
50
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class ConfigLoader:
    """
    Loads and provides structured access to a YAML configuration file.

    Parameters
    ----------
    config_path : str | Path
        Absolute or relative path to the ``.yaml`` file.

    Raises
    ------
    FileNotFoundError
        If *config_path* does not point to an existing file.
    yaml.YAMLError
        If the file contains invalid YAML syntax.
    """

    def __init__(self, config_path: str | Path) -> None:
        self._config_path: Path = Path(config_path).resolve()
        self._data: dict[str, Any] = {}
        self._load()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Read and parse the YAML file into ``self._data``."""
        if not self._config_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {self._config_path}"
            )
        logger.debug("Loading configuration from: %s", self._config_path)
        with self._config_path.open("r", encoding="utf-8") as fh:
            self._data = yaml.safe_load(fh) or {}
        logger.debug(
            "Configuration loaded successfully (%d top-level keys).",
            len(self._data),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Retrieve a value using dot-separated key notation.

        Parameters
        ----------
        key_path : str
            Dot-separated path, e.g. ``"data_generation.num_stores"``.
        default : Any, optional
            Returned when the key is absent at any level (default ``None``).

        Returns
        -------
        Any
            The resolved value, or *default* if the path does not exist.

        Examples
        --------
        >>> cfg.get("date_range.start_date")
        '2022-01-01'
        >>> cfg.get("nonexistent.key", default="fallback")
        'fallback'
        """
        keys = key_path.split(".")
        node: Any = self._data
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                logger.debug(
                    "Key '%s' not found in config; returning default=%r.",
                    key_path,
                    default,
                )
                return default
            node = node[key]
        return node

    def get_required(self, key_path: str) -> Any:
        """
        Retrieve a value; raise ``KeyError`` if the path is absent.

        Parameters
        ----------
        key_path : str
            Dot-separated config path.

        Raises
        ------
        KeyError
            If the key does not exist anywhere along the path.
        """
        value = self.get(key_path, default=_SENTINEL)
        if value is _SENTINEL:
            raise KeyError(
                f"Required configuration key '{key_path}' is missing in "
                f"{self._config_path}."
            )
        return value

    def as_dict(self) -> dict[str, Any]:
        """Return a shallow copy of the entire configuration as a plain dict."""
        return dict(self._data)

    @property
    def config_path(self) -> Path:
        """Absolute path of the loaded configuration file."""
        return self._config_path

    def __repr__(self) -> str:
        return f"ConfigLoader(config_path={self._config_path!r})"


# ---------------------------------------------------------------------------
# Sentinel object (distinguishes "key missing" from "value is None")
# ---------------------------------------------------------------------------
_SENTINEL = object()


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def load_config(config_path: str | Path) -> ConfigLoader:
    """
    Construct and return a :class:`ConfigLoader` from *config_path*.

    This is the primary entry-point used by all modules.

    Parameters
    ----------
    config_path : str | Path
        Path to the YAML configuration file.

    Returns
    -------
    ConfigLoader
        A ready-to-use configuration accessor.

    Examples
    --------
    >>> cfg = load_config("configs/config.yaml")
    >>> cfg.get("project.name")
    'Retail Sales Forecasting MLOps'
    """
    return ConfigLoader(config_path)
