"""
tests/test_common_utils.py
===========================
Unit tests for src/common utilities:
* yaml_loader.ConfigLoader
* file_utils helper functions
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.yaml_loader import load_config, ConfigLoader
from src.common.file_utils import (
    get_project_root,
    resolve_path,
    ensure_directory,
    save_dataframe_to_csv,
)
import pandas as pd


class TestConfigLoader:
    """Tests for ConfigLoader / load_config."""

    def test_load_returns_config_loader(self):
        cfg = load_config(_ROOT / "configs" / "config.yaml")
        assert isinstance(cfg, ConfigLoader)

    def test_get_existing_key(self, config):
        val = config.get("project.name")
        assert val is not None
        assert isinstance(val, str)

    def test_get_missing_key_returns_default(self, config):
        val = config.get("nonexistent.deep.key", default="fallback")
        assert val == "fallback"

    def test_get_required_raises_on_missing(self, config):
        with pytest.raises(KeyError):
            config.get_required("totally.missing.key")

    def test_as_dict_returns_dict(self, config):
        d = config.as_dict()
        assert isinstance(d, dict)
        assert len(d) > 0

    def test_file_not_found_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")


class TestFileUtils:
    """Tests for file_utils helpers."""

    def test_get_project_root_returns_path(self):
        root = get_project_root()
        assert isinstance(root, Path)
        assert (root / "configs").is_dir()

    def test_resolve_path_absolute_unchanged(self, tmp_path):
        resolved = resolve_path(tmp_path)
        assert resolved == tmp_path

    def test_ensure_directory_creates_dir(self, tmp_path):
        new_dir = tmp_path / "a" / "b" / "c"
        result = ensure_directory(new_dir)
        assert result.is_dir()

    def test_save_dataframe_to_csv(self, tmp_path):
        df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
        out = save_dataframe_to_csv(df, tmp_path, "test_output.csv")
        assert out.exists()
        loaded = pd.read_csv(out)
        assert len(loaded) == 3
        assert list(loaded.columns) == ["a", "b"]

    def test_save_empty_dataframe_raises(self, tmp_path):
        df = pd.DataFrame()
        with pytest.raises(ValueError):
            save_dataframe_to_csv(df, tmp_path, "empty.csv")
