"""
src/common/__init__.py
======================
Package initialiser for the *common* utility layer.

The common package exposes three modules that are used by every other
sub-package in the project:

* ``logger``      – enterprise logging factory (wraps Python logging)
* ``yaml_loader`` – YAML configuration loader with dot-notation access
* ``file_utils``  – filesystem helpers (path resolution, directory creation, …)

All other packages should import from here rather than reaching into
individual modules directly, e.g.::

    from src.common import get_logger, load_config
"""

from src.common.logger import get_logger
from src.common.yaml_loader import load_config, ConfigLoader
from src.common.file_utils import (
    ensure_directory,
    get_project_root,
    resolve_path,
    list_csv_files,
)

__all__ = [
    "get_logger",
    "load_config",
    "ConfigLoader",
    "ensure_directory",
    "get_project_root",
    "resolve_path",
    "list_csv_files",
]
