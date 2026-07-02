"""
src/__init__.py
===============
Top-level package initialiser for the retail-sales-forecasting-mlops source tree.

Importing this package does nothing on its own; sub-packages (common,
data_generation, models, pipelines, utils) must be imported explicitly.
This file exists solely to mark *src* as a Python package so that absolute
imports such as ``from src.common.logger import get_logger`` resolve correctly
regardless of the working directory.
"""
