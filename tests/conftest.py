"""
tests/conftest.py
=================
Shared pytest fixtures used by all test modules in this package.

Provides:
* ``config``         – ConfigLoader for ``configs/config.yaml``
* ``dataset_config`` – ConfigLoader for ``configs/dataset_config.yaml``
* ``products_df``    – a small pre-generated products DataFrame
* ``stores_df``      – a small pre-generated stores DataFrame
* ``customers_df``   – a small pre-generated customers DataFrame
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure project root is on path for imports
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.common.yaml_loader import load_config
from src.data_generation.generate_products import ProductGenerator
from src.data_generation.generate_stores import StoreGenerator
from src.data_generation.generate_customers import CustomerGenerator


@pytest.fixture(scope="session")
def config():
    """Loaded project config.yaml."""
    return load_config(_ROOT / "configs" / "config.yaml")


@pytest.fixture(scope="session")
def dataset_config():
    """Loaded dataset_config.yaml."""
    return load_config(_ROOT / "configs" / "dataset_config.yaml")


@pytest.fixture(scope="session")
def products_df(config, dataset_config):
    """Small product DataFrame (uses config num_products value)."""
    gen = ProductGenerator(config, dataset_config)
    return gen.generate()


@pytest.fixture(scope="session")
def stores_df(config, dataset_config):
    """Small store DataFrame."""
    gen = StoreGenerator(config, dataset_config)
    return gen.generate()


@pytest.fixture(scope="session")
def customers_df(config, dataset_config):
    """Small customer DataFrame."""
    gen = CustomerGenerator(config, dataset_config)
    return gen.generate()
