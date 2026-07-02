"""
src/data_generation/__init__.py
================================
Package initialiser for the *data_generation* sub-package.

Exposes the eight generator classes at the package level so that calling
code can import them cleanly::

    from src.data_generation import (
        ProductGenerator,
        StoreGenerator,
        CustomerGenerator,
        SupplierGenerator,
        SalesGenerator,
        InventoryGenerator,
        PromotionGenerator,
        HolidayGenerator,
    )
"""

from src.data_generation.generate_products import ProductGenerator
from src.data_generation.generate_stores import StoreGenerator
from src.data_generation.generate_customers import CustomerGenerator
from src.data_generation.generate_suppliers import SupplierGenerator
from src.data_generation.generate_sales import SalesGenerator
from src.data_generation.generate_inventory import InventoryGenerator
from src.data_generation.generate_holidays import HolidayGenerator

__all__ = [
    "ProductGenerator",
    "StoreGenerator",
    "CustomerGenerator",
    "SupplierGenerator",
    "SalesGenerator",
    "InventoryGenerator",
    "HolidayGenerator",
]
