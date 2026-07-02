"""
configs/constants.py
====================
Project-wide string constants that are used as dictionary/column keys, file
format identifiers, and status labels.  Centralising them here prevents typos
and makes refactoring trivial – change a constant here and the change ripples
to every import site automatically.

These are *true* constants (they never vary by environment), so they live in
Python rather than in a YAML file.  All environment-specific or
count-specific values belong in config.yaml / dataset_config.yaml.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Column name constants – primary & foreign key names shared across datasets
# ---------------------------------------------------------------------------


class Columns:
    """Canonical column/field names used across all datasets."""

    # --- Identifiers ---
    PRODUCT_ID: str = "product_id"
    STORE_ID: str = "store_id"
    CUSTOMER_ID: str = "customer_id"
    SUPPLIER_ID: str = "supplier_id"
    SALE_ID: str = "sale_id"
    INVENTORY_ID: str = "inventory_id"
    PROMOTION_ID: str = "promotion_id"
    HOLIDAY_ID: str = "holiday_id"

    # --- Temporal ---
    DATE: str = "date"
    SALE_DATE: str = "sale_date"
    CREATED_AT: str = "created_at"
    UPDATED_AT: str = "updated_at"
    START_DATE: str = "start_date"
    END_DATE: str = "end_date"

    # --- Common ---
    STATUS: str = "status"
    NAME: str = "name"
    DESCRIPTION: str = "description"
    CATEGORY: str = "category"
    REGION: str = "region"

    # --- Product columns ---
    PRODUCT_NAME: str = "product_name"
    SUBCATEGORY: str = "subcategory"
    UNIT_PRICE: str = "unit_price"
    UNIT_COST: str = "unit_cost"
    REORDER_POINT: str = "reorder_point"
    MAX_STOCK: str = "max_stock"
    LEAD_TIME_DAYS: str = "lead_time_days"
    WEIGHT_KG: str = "weight_kg"
    IS_PERISHABLE: str = "is_perishable"

    # --- Store columns ---
    STORE_NAME: str = "store_name"
    STORE_TYPE: str = "store_type"
    CITY: str = "city"
    STATE: str = "state"
    ZIP_CODE: str = "zip_code"
    STORE_SIZE_SQFT: str = "store_size_sqft"
    EMPLOYEE_COUNT: str = "employee_count"
    OPEN_DATE: str = "open_date"

    # --- Customer columns ---
    FIRST_NAME: str = "first_name"
    LAST_NAME: str = "last_name"
    EMAIL: str = "email"
    PHONE: str = "phone"
    GENDER: str = "gender"
    AGE: str = "age"
    SEGMENT: str = "segment"
    LOYALTY_TIER: str = "loyalty_tier"
    REGISTRATION_DATE: str = "registration_date"

    # --- Supplier columns ---
    SUPPLIER_NAME: str = "supplier_name"
    CONTACT_NAME: str = "contact_name"
    CONTACT_EMAIL: str = "contact_email"
    PAYMENT_TERMS: str = "payment_terms"
    RATING: str = "rating"

    # --- Sales columns ---
    QUANTITY: str = "quantity"
    UNIT_PRICE_AT_SALE: str = "unit_price_at_sale"
    DISCOUNT_RATE: str = "discount_rate"
    DISCOUNT_AMOUNT: str = "discount_amount"
    NET_AMOUNT: str = "net_amount"
    GROSS_AMOUNT: str = "gross_amount"
    TAX_AMOUNT: str = "tax_amount"
    TOTAL_AMOUNT: str = "total_amount"
    PAYMENT_METHOD: str = "payment_method"
    CHANNEL: str = "channel"
    IS_RETURN: str = "is_return"

    # --- Inventory columns ---
    QUANTITY_ON_HAND: str = "quantity_on_hand"
    QUANTITY_RESERVED: str = "quantity_reserved"
    QUANTITY_AVAILABLE: str = "quantity_available"
    LAST_RESTOCK_DATE: str = "last_restock_date"
    REORDER_TRIGGERED: str = "reorder_triggered"
    LOCATION: str = "location"
    SNAPSHOT_DATE: str = "snapshot_date"

    # --- Promotion columns ---
    PROMOTION_NAME: str = "promotion_name"
    PROMOTION_TYPE: str = "promotion_type"
    DISCOUNT_PERCENTAGE: str = "discount_percentage"
    MIN_PURCHASE_AMOUNT: str = "min_purchase_amount"
    MAX_USES: str = "max_uses"
    CURRENT_USES: str = "current_uses"

    # --- Holiday columns ---
    HOLIDAY_NAME: str = "holiday_name"
    HOLIDAY_TYPE: str = "holiday_type"
    IMPACT_LEVEL: str = "impact_level"
    IS_RECURRING: str = "is_recurring"


# ---------------------------------------------------------------------------
# Dataset status constants
# ---------------------------------------------------------------------------


class Status:
    """Reusable status strings shared across multiple datasets."""

    ACTIVE: str = "Active"
    INACTIVE: str = "Inactive"
    DISCONTINUED: str = "Discontinued"
    OPEN: str = "Open"
    CLOSED: str = "Closed"
    COMPLETED: str = "Completed"
    RETURNED: str = "Returned"
    CANCELLED: str = "Cancelled"
    PENDING: str = "Pending"


# ---------------------------------------------------------------------------
# Dataset names – used as logging tags and validation report keys
# ---------------------------------------------------------------------------


class DatasetName:
    """Canonical dataset identifier strings."""

    PRODUCTS: str = "products"
    STORES: str = "stores"
    CUSTOMERS: str = "customers"
    SUPPLIERS: str = "suppliers"
    SALES: str = "sales"
    INVENTORY: str = "inventory"
    PROMOTIONS: str = "promotions"
    HOLIDAYS: str = "holidays"


# ---------------------------------------------------------------------------
# Validation error types
# ---------------------------------------------------------------------------


class ValidationError:
    """Standard validation error category labels."""

    DUPLICATE_ID: str = "duplicate_id"
    MISSING_FOREIGN_KEY: str = "missing_foreign_key"
    INVALID_DATE: str = "invalid_date"
    NEGATIVE_QUANTITY: str = "negative_quantity"
    NEGATIVE_PRICE: str = "negative_price"
    NULL_REQUIRED_FIELD: str = "null_required_field"
    OUT_OF_RANGE: str = "out_of_range"
    INVALID_STATUS: str = "invalid_status"


# ---------------------------------------------------------------------------
# Ingestion layer constants – added in feature/data-ingestion
# ---------------------------------------------------------------------------


class BronzeTable:
    """Delta table names for the bronze layer."""

    PRODUCTS: str = "bronze_products"
    STORES: str = "bronze_stores"
    CUSTOMERS: str = "bronze_customers"
    SUPPLIERS: str = "bronze_suppliers"
    SALES: str = "bronze_sales"
    INVENTORY: str = "bronze_inventory"
    PROMOTIONS: str = "bronze_promotions"
    HOLIDAYS: str = "bronze_holidays"


class IngestionStatus:
    """Per-dataset ingestion result labels."""

    SUCCESS: str = "SUCCESS"
    FAILED: str = "FAILED"
    SKIPPED: str = "SKIPPED"
    SCHEMA_MISMATCH: str = "SCHEMA_MISMATCH"
    QUALITY_FAILED: str = "QUALITY_FAILED"


class QualityCheckType:
    """Data quality check category labels."""

    NULL_CHECK: str = "null_check"
    DUPLICATE_CHECK: str = "duplicate_check"
    RANGE_CHECK: str = "range_check"
    FOREIGN_KEY_CHECK: str = "foreign_key_check"
    DATE_VALIDITY_CHECK: str = "date_validity_check"
    NEGATIVE_VALUE_CHECK: str = "negative_value_check"
    SCHEMA_VALIDATION: str = "schema_validation"


class SparkConfig:
    """Spark configuration key constants."""

    SHUFFLE_PARTITIONS: str = "spark.sql.shuffle.partitions"
    AQE_ENABLED: str = "spark.sql.adaptive.enabled"
    DELTA_EXTENSIONS: str = "spark.sql.extensions"
    DELTA_CATALOG: str = "spark.sql.catalog.spark_catalog"
    DELTA_EXTENSION_CLASS: str = "io.delta.sql.DeltaSparkSessionExtension"
    DELTA_CATALOG_CLASS: str = "org.apache.spark.sql.delta.catalog.DeltaCatalog"
