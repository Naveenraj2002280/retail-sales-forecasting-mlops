"""
src/common/logger.py
====================
Enterprise logging factory for the entire project.

Every module obtains its logger through ``get_logger(__name__)``.  The first
call to ``get_logger`` (or an explicit call to ``setup_logging``) bootstraps
the logging system from ``configs/logging.yaml``.  Subsequent calls reuse the
already-configured handlers so that no duplicate log entries are produced.

Design goals
------------
* Single configuration source: ``configs/logging.yaml`` (path is
  resolved automatically relative to the project root).
* Idempotent setup: calling ``setup_logging`` multiple times is safe.
* Graceful fallback: if the YAML config is unavailable the module falls back
  to a sensible ``basicConfig`` so that logging never silently disappears.
* No hardcoded paths: the YAML config path is read from ``config.yaml`` when
  available, otherwise the default ``configs/logging.yaml`` is used.

Usage
-----
>>> from src.common.logger import get_logger
>>> logger = get_logger(__name__)
>>> logger.info("Generator started.")
"""

from __future__ import annotations

import logging
import logging.config
import os
from pathlib import Path
from typing import Optional

import yaml

# ---------------------------------------------------------------------------
# Module-level state – tracks whether setup has already been performed
# ---------------------------------------------------------------------------
_logging_configured: bool = False

# Default path, relative to project root
_DEFAULT_LOGGING_CONFIG: str = "configs/logging.yaml"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _project_root() -> Path:
    """
    Return the absolute project root directory.

    Resolution strategy: walk up from this file until a directory containing
    ``configs/`` is found.  Falls back to the current working directory.
    """
    current = Path(__file__).resolve().parent
    # Walk up a maximum of 5 levels
    for _ in range(5):
        if (current / "configs").is_dir():
            return current
        current = current.parent
    return Path.cwd()


def _ensure_log_dirs(logging_config: dict) -> None:
    """
    Pre-create any log directories referenced in *logging_config*.

    Python's ``RotatingFileHandler`` raises ``FileNotFoundError`` if the
    target directory does not exist.  This helper creates it proactively.
    """
    handlers = logging_config.get("handlers", {})
    for handler_cfg in handlers.values():
        filename: Optional[str] = handler_cfg.get("filename")
        if filename:
            log_dir = Path(filename).parent
            log_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def setup_logging(
    config_path: Optional[str | Path] = None,
    default_level: int = logging.INFO,
) -> None:
    """
    Initialise the logging system from a YAML configuration file.

    This function is **idempotent**: if logging has already been configured
    in this process, subsequent calls are no-ops.

    Parameters
    ----------
    config_path : str | Path | None
        Explicit path to ``logging.yaml``.  When ``None``, the function
        resolves the path automatically using the project root.
    default_level : int
        Fallback level used when the YAML file cannot be loaded
        (default: ``logging.INFO``).
    """
    global _logging_configured
    if _logging_configured:
        return

    root = _project_root()

    if config_path is None:
        config_path = root / _DEFAULT_LOGGING_CONFIG
    else:
        config_path = Path(config_path)

    # Resolve relative filename paths inside the YAML against the project root
    if config_path.exists():
        try:
            with config_path.open("r", encoding="utf-8") as fh:
                log_cfg: dict = yaml.safe_load(fh)

            # Rewrite relative filenames so they are anchored at project root
            for handler_cfg in log_cfg.get("handlers", {}).values():
                raw_filename = handler_cfg.get("filename")
                if raw_filename and not Path(raw_filename).is_absolute():
                    handler_cfg["filename"] = str(root / raw_filename)

            _ensure_log_dirs(log_cfg)
            logging.config.dictConfig(log_cfg)
            _logging_configured = True

            bootstrap = logging.getLogger(__name__)
            bootstrap.debug(
                "Logging configured from: %s", config_path
            )
            return
        except Exception as exc:  # noqa: BLE001
            # Fall through to basicConfig
            print(
                f"[WARNING] Could not load logging config from {config_path}: "
                f"{exc}. Falling back to basicConfig."
            )
    else:
        print(
            f"[WARNING] Logging config not found at {config_path}. "
            "Falling back to basicConfig."
        )

    # --- Fallback ---
    logging.basicConfig(
        level=default_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    _logging_configured = True


def get_logger(name: str) -> logging.Logger:
    """
    Return a named :class:`logging.Logger`, bootstrapping the logging system
    on first call.

    Parameters
    ----------
    name : str
        Logger name – pass ``__name__`` from the calling module so that log
        records include the full dotted module path.

    Returns
    -------
    logging.Logger
        Configured logger instance.

    Examples
    --------
    >>> logger = get_logger(__name__)
    >>> logger.info("Starting data generation.")
    """
    setup_logging()
    return logging.getLogger(name)
