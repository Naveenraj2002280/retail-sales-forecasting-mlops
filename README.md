# Retail Sales Forecasting MLOps

An end-to-end, production-grade AI/ML platform for **Sales Forecasting** and **Inventory Forecasting** built on Databricks, PySpark, Delta Lake, MLflow, Python, and GitHub.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [Branch Roadmap](#branch-roadmap)
4. [Feature Branch: data-generation](#feature-branch-data-generation)
   - [Dataset Descriptions](#dataset-descriptions)
   - [Dataset Relationships (ERD)](#dataset-relationships-erd)
   - [Configuration System](#configuration-system)
   - [How to Execute](#how-to-execute)
   - [Output Files](#output-files)
5. [Logging](#logging)
6. [Testing](#testing)
7. [Coding Standards](#coding-standards)
8. [Contributing](#contributing)

---

## Project Overview

This repository implements an enterprise AI/ML platform for a retail organisation managing sales, inventory, products, and store operations across multiple regions.

**Goals:**
- Generate realistic synthetic datasets that simulate a live retail business
- Build a reproducible, config-driven data pipeline
- Serve as the data foundation for downstream ML feature engineering, model training, and prediction serving

**Technology Stack:**

| Layer               | Technology                        |
|---------------------|-----------------------------------|
| Data Platform       | Databricks + PySpark + Delta Lake |
| ML Tracking         | MLflow                            |
| Orchestration       | GitHub Actions / Databricks Jobs  |
| Language            | Python 3.11+                      |
| Config Management   | YAML                              |
| Testing             | pytest                            |
| Code Quality        | ruff, mypy                        |

---

## Repository Structure

```
retail-sales-forecasting-mlops/
│
├── README.md                        # This file
├── requirements.txt                 # Pinned Python dependencies
├── .gitignore
├── LICENSE
│
├── configs/                         # All project configuration (no hardcoded values)
│   ├── config.yaml                  # Main config: record counts, paths, seeds, dates
│   ├── dataset_config.yaml          # Domain values: categories, ranges, statuses
│   ├── logging.yaml                 # Logging handlers, formatters, levels
│   └── constants.py                 # Python string constants (column names, status labels)
│
├── src/                             # All application source code
│   ├── __init__.py
│   │
│   ├── common/                      # Shared utilities used by every module
│   │   ├── __init__.py
│   │   ├── logger.py                # Enterprise logging factory
│   │   ├── yaml_loader.py           # YAML config loader with dot-notation access
│   │   └── file_utils.py            # Path resolution, directory creation, CSV I/O
│   │
│   ├── data_generation/             # Synthetic dataset generators (this branch)
│   │   ├── __init__.py
│   │   ├── base_generator.py        # Abstract base class with shared validation helpers
│   │   ├── generate_products.py     # ProductGenerator
│   │   ├── generate_stores.py       # StoreGenerator
│   │   ├── generate_customers.py    # CustomerGenerator
│   │   ├── generate_suppliers.py    # SupplierGenerator
│   │   ├── generate_holidays.py     # HolidayGenerator
│   │   ├── generate_promotions.py   # PromotionGenerator
│   │   ├── generate_sales.py        # SalesGenerator
│   │   └── generate_inventory.py   # InventoryGenerator
│   │
│   ├── models/                      # ML model classes (future branches)
│   ├── pipelines/                   # Databricks pipeline stages (future branches)
│   └── utils/                       # Domain-specific utilities (future branches)
│
├── data/
│   ├── raw/                         # Generated CSV files land here
│   ├── processed/                   # Cleaned / transformed data (future)
│   └── feature_store/               # Feature tables (future)
│
├── tests/                           # pytest test suite
│   ├── __init__.py
│   ├── conftest.py                  # Shared fixtures
│   ├── test_common_utils.py
│   ├── test_generate_products.py
│   ├── test_generate_stores.py
│   ├── test_generate_sales.py
│   ├── test_generate_inventory.py
│   └── test_generate_holidays.py
│
├── scripts/
│   └── run_data_generation.py       # Main execution entry-point
│
├── notebooks/                       # Exploratory Jupyter notebooks
├── architecture/                    # Architecture diagrams
├── docs/                            # Extended documentation
├── images/                          # Diagrams and screenshots
└── dashboard/                       # Streamlit dashboard (future)
```

---

## Branch Roadmap

| Branch                        | Scope                                              | Status        |
|-------------------------------|----------------------------------------------------|---------------|
| `feature/data-generation`     | Synthetic dataset generation framework             | ✅ Complete   |
| `feature/data-ingestion`      | Load raw CSVs into Delta Lake bronze tables        | **Current**   |
| `feature/feature-engineering` | PySpark feature pipelines, feature store           | Planned       |
| `feature/model-training`      | MLflow experiment tracking, model training         | Planned       |
| `feature/prediction-pipeline` | Batch and real-time inference                      | Planned       |
| `feature/dashboard`           | Streamlit / Databricks SQL dashboard               | Planned       |
| `feature/mlops-automation`    | CI/CD, model registry, monitoring                  | Planned       |

---

## Feature Branch: data-generation

### Dataset Descriptions

| File              | Description                                              | Rows (default) |
|-------------------|----------------------------------------------------------|----------------|
| `products.csv`    | Product master: pricing, cost, stock thresholds          | 200            |
| `stores.csv`      | Store master: location, type, region, size               | 50             |
| `customers.csv`   | Customer master: demographics, segment, loyalty tier     | 5,000          |
| `suppliers.csv`   | Supplier master: category, terms, rating                 | 30             |
| `sales.csv`       | Sales transactions: amounts, discounts, channel          | 100,000        |
| `inventory.csv`   | Daily inventory snapshots: quantities, reorder flags     | 50,000         |
| `promotions.csv`  | Promotional campaigns: type, discount %, validity window | 500            |
| `holidays.csv`    | Retail calendar: fixed and variable holiday events       | ~100           |

All row counts are configurable in `configs/config.yaml`.

---

### Dataset Relationships (ERD)

```
suppliers (supplier_id) PK
    │
    │ (future FK after data ingestion)
    ▼
products (product_id) PK
    │                   │
    ▼                   ▼
sales (sale_id)    inventory (inventory_id)
    │   FK→ store_id    │   FK→ store_id
    │   FK→ customer_id │
    │                   │
stores (store_id) PK ◄──┘
    │
customers (customer_id) PK
    │
    └──► sales.customer_id

promotions  ── (linked to sales via promotion_id in future feature engineering)
holidays    ── (time-dimension table joined on sale_date in feature engineering)
```

**Key relationships:**

| Dataset     | Foreign Keys                                    |
|-------------|-------------------------------------------------|
| `sales`     | `product_id` → products, `store_id` → stores, `customer_id` → customers |
| `inventory` | `product_id` → products, `store_id` → stores   |

---

### Configuration System

All runtime values live in YAML files under `configs/`. Nothing is hardcoded in Python.

**`configs/config.yaml`** – top-level settings:

```yaml
data_generation:
  num_stores:     50
  num_products:   200
  num_customers:  5000
  num_suppliers:  30
  num_sales:      100000
  num_inventory:  50000
  num_promotions: 500

date_range:
  start_date: "2022-01-01"
  end_date:   "2024-12-31"

random_seed: 42

paths:
  raw_data_dir: "data/raw"
```

**`configs/dataset_config.yaml`** – domain-specific values:

```yaml
products:
  categories: [Electronics, Clothing, Groceries, ...]
  price_range: { min: 1.99, max: 1999.99 }

stores:
  regions: [North, South, East, West, Central]
  store_types: [Superstore, Express, Online, ...]
```

**`configs/constants.py`** – Python string constants for column names, statuses, and dataset names. These are `True` constants (never vary by environment).

To change the number of records or date range, edit `config.yaml`. No Python file needs to be touched.

---

### How to Execute

#### Prerequisites

```bash
# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

#### Run the full pipeline

```bash
# From the repository root
python scripts/run_data_generation.py
```

#### Custom config paths

```bash
python scripts/run_data_generation.py \
    --config configs/config.yaml \
    --dataset-config configs/dataset_config.yaml
```

#### Expected console output

```
2024-01-15 09:00:00 | INFO     | run_data_generation | main:87 | ============================================================
2024-01-15 09:00:00 | INFO     | run_data_generation | main:88 | Retail Sales Forecasting – Data Generation Pipeline
...
2024-01-15 09:00:05 | INFO     | run_data_generation | main:145 | DATA GENERATION PIPELINE SUMMARY
2024-01-15 09:00:05 | INFO     | run_data_generation | main:149 |   products         PASS ✓
2024-01-15 09:00:05 | INFO     | run_data_generation | main:149 |   stores           PASS ✓
2024-01-15 09:00:05 | INFO     | run_data_generation | main:149 |   customers        PASS ✓
2024-01-15 09:00:05 | INFO     | run_data_generation | main:149 |   suppliers        PASS ✓
2024-01-15 09:00:05 | INFO     | run_data_generation | main:149 |   holidays         PASS ✓
2024-01-15 09:00:05 | INFO     | run_data_generation | main:149 |   promotions       PASS ✓
2024-01-15 09:00:05 | INFO     | run_data_generation | main:149 |   sales            PASS ✓
2024-01-15 09:00:05 | INFO     | run_data_generation | main:149 |   inventory        PASS ✓
2024-01-15 09:00:05 | INFO     | run_data_generation | main:151 | Total pipeline time: 12.34 seconds
2024-01-15 09:00:05 | INFO     | run_data_generation | main:155 | Overall result: ALL PASSED ✓
```

---

### Output Files

After execution, all CSV files are written to `data/raw/`:

```
data/raw/
├── products.csv
├── stores.csv
├── customers.csv
├── suppliers.csv
├── sales.csv
├── inventory.csv
├── promotions.csv
└── holidays.csv
```

File names, delimiter, encoding, and output directory are all configurable in `config.yaml`.

---

## Logging

The project uses Python's built-in `logging` module configured via `configs/logging.yaml`.

- **Console handler** – all DEBUG+ messages printed to stdout
- **File handler** – `logs/retail_forecasting.log` (rotating, 10 MB, 5 backups)
- **Error file handler** – `logs/retail_forecasting_errors.log` (ERROR+ only)

Every module obtains its logger via:

```python
from src.common.logger import get_logger
logger = get_logger(__name__)
```

The logging system is bootstrapped once on first call; all subsequent calls reuse the configured handlers.

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov-report=term-missing

# Run a specific test file
pytest tests/test_generate_products.py -v
```

Test structure:

| File                          | Covers                              |
|-------------------------------|-------------------------------------|
| `test_common_utils.py`        | ConfigLoader, file_utils helpers    |
| `test_generate_products.py`   | ProductGenerator generate/validate  |
| `test_generate_stores.py`     | StoreGenerator generate/validate    |
| `test_generate_sales.py`      | SalesGenerator FK integrity, maths  |
| `test_generate_inventory.py`  | InventoryGenerator quantity rules   |
| `test_generate_holidays.py`   | HolidayGenerator date range         |

---

## Coding Standards

- **PEP 8** enforced via `ruff`
- **Type hints** on all public methods and functions
- **Docstrings** on every class, method, and module (NumPy/Google style)
- **Exception handling** with specific exception types (no bare `except`)
- **No hardcoded values** – every configurable value lives in a YAML file
- **OOP** for all generators; shared logic in `BaseGenerator`
- **Logging** in every module via the shared `get_logger` factory
- **Configuration-driven** – changing behaviour requires only YAML edits

---

## Contributing

1. Create a feature branch from `main`: `git checkout -b feature/your-feature`
2. Follow the coding standards above
3. Write unit tests for any new logic
4. Ensure `pytest tests/ -v` passes before opening a PR
5. Keep PRs focused on a single concern

---

*Built to enterprise standards – designed so that every future branch (data ingestion, feature engineering, model training, prediction pipeline, dashboard) can be added without modifying the existing codebase.*

---

## Feature Branch: data-ingestion

### Architecture Overview

The ingestion pipeline implements a **Medallion Architecture** bronze layer using PySpark and Delta Lake. Raw CSV files generated in the previous branch are read, validated, cleaned, and written as Delta tables under `data/bronze/`.

```
data/raw/*.csv
    │
    ▼  [CSVReader]
Raw Spark DataFrame
    │
    ▼  [SchemaValidator]
Schema-validated DataFrame
    │
    ▼  [DataQualityChecker]
Quality Report (null ratio, duplicate ratio, FK checks)
    │
    ▼  [DataCleaner]
Cleaned DataFrame
  ├── snake_case column names
  ├── trimmed strings
  ├── duplicates removed
  ├── types cast (numeric, date, boolean)
    │
    ▼  [DeltaWriter]
data/bronze/<dataset>/  ←  Delta table (partitioned)
```

### Pipeline Flow

1. **SparkSessionFactory** — Creates a single Spark session from YAML config with Delta Lake extensions enabled.
2. **CSVReader** — Reads any CSV with an explicit DDL schema from `dataset_config.yaml`. Raises `DataSourceNotFoundException` or `EmptyDatasetException` on failure.
3. **SchemaValidator** — Checks required columns are present, detects type mismatches, raises `SchemaValidationException` on hard failures.
4. **DataQualityChecker** — Runs null ratio, duplicate ratio, negative-value, and date validity checks. Returns a structured `QualityReport`.
5. **DataCleaner** — Standardises column names, trims strings, removes duplicates, casts types.
6. **DeltaWriter** — Writes the cleaned DataFrame to a partitioned Delta table in the bronze layer.
7. **IngestionPipeline** — Thin coordinator that sequences steps 2–6 for a single dataset and returns a `PipelineResult`.
8. **IngestionManager** — Iterates all configured datasets through the pipeline and prints the final summary table.
9. **BronzeLoader** — Read-only access to bronze tables for downstream pipelines.

### Folder Structure

```
src/data_ingestion/
├── __init__.py              # Package exports
├── spark_session.py         # SparkSessionFactory (config-driven, Delta-enabled)
├── csv_reader.py            # CSVReader (DDL schema, error handling)
├── schema_validator.py      # SchemaValidator + ValidationReport DTO
├── data_quality.py          # DataQualityChecker + QualityReport DTO
├── data_cleaner.py          # DataCleaner (cast, trim, dedup, boolean)
├── delta_writer.py          # DeltaWriter (partition, merge schema)
├── bronze_loader.py         # BronzeLoader (read-layer for downstream)
├── ingestion_pipeline.py    # IngestionPipeline (single-dataset coordinator)
├── ingestion_manager.py     # IngestionManager (multi-dataset orchestrator)
└── exceptions.py            # Custom exception hierarchy

scripts/
└── run_ingestion.py         # Main entry-point with CLI args

tests/
├── conftest_ingestion.py    # SparkSession + sample DataFrame fixtures
├── test_spark_session.py    # SparkSessionFactory unit tests
├── test_csv_reader.py       # CSVReader unit tests
├── test_schema_validator.py # SchemaValidator unit tests
├── test_data_quality.py     # DataQualityChecker unit tests
├── test_data_cleaner.py     # DataCleaner unit tests
└── test_delta_writer.py     # DeltaWriter unit tests

data/
├── raw/                     # Input: CSV files from data-generation branch
└── bronze/                  # Output: Delta tables (partitioned)
    ├── products/
    ├── stores/
    ├── customers/
    ├── suppliers/
    ├── holidays/
    ├── promotions/
    ├── sales/
    └── inventory/
```

### Configuration

All ingestion settings live in `configs/config.yaml` under the `ingestion:` key.  No values are hardcoded in Python.

```yaml
ingestion:
  bronze_base_path: "data/bronze"
  spark:
    app_name: "RetailSalesForecasting-Ingestion"
    master: "local[*]"
    shuffle_partitions: 8
    adaptive_query_execution: true
  csv:
    header: true
    infer_schema: false
    delimiter: ","
    mode: "PERMISSIVE"
  delta:
    write_mode: "overwrite"
    merge_schema: true
  quality:
    max_null_ratio: 0.05
    max_duplicate_ratio: 0.01
  datasets:
    - products
    - stores
    - customers
    - suppliers
    - holidays
    - promotions
    - sales
    - inventory
```

Dataset-specific schema definitions, partition columns, primary keys, and FK rules live in `configs/dataset_config.yaml` under the `ingestion:` key.

### How to Execute

#### Prerequisites

```bash
# 1 — Generate raw CSVs (if not already done)
python scripts/run_data_generation.py

# 2 — Install dependencies (if not already installed)
pip install -r requirements.txt
```

#### Run full ingestion pipeline

```bash
python scripts/run_ingestion.py
```

#### Run specific datasets only

```bash
python scripts/run_ingestion.py --datasets products stores sales
```

#### Custom config paths

```bash
python scripts/run_ingestion.py \
    --config configs/config.yaml \
    --dataset-config configs/dataset_config.yaml
```

#### Expected output

```
2024-01-15 09:05:00 | INFO | IngestionManager | ======================================================================
2024-01-15 09:05:00 | INFO | IngestionManager | Retail Sales Forecasting – Data Ingestion Pipeline
2024-01-15 09:05:00 | INFO | IngestionManager | Datasets to ingest (8): products, stores, customers, ...
...
2024-01-15 09:08:00 | INFO | IngestionManager | DATA INGESTION PIPELINE SUMMARY
2024-01-15 09:08:00 | INFO | IngestionManager |   Dataset               Status              Rows       Time(s)
2024-01-15 09:08:00 | INFO | IngestionManager |   products              SUCCESS              200      12.34  ✓
2024-01-15 09:08:00 | INFO | IngestionManager |   stores                SUCCESS               50       3.21  ✓
2024-01-15 09:08:00 | INFO | IngestionManager |   customers             SUCCESS             5000      18.45  ✓
2024-01-15 09:08:00 | INFO | IngestionManager |   ...
2024-01-15 09:08:00 | INFO | IngestionManager |   Overall result: ALL PASSED ✓
```

### Expected Output

After execution, Delta tables are written to `data/bronze/`:

```
data/bronze/
├── products/           ← Partitioned by category
├── stores/             ← Partitioned by region
├── customers/          ← Partitioned by segment
├── suppliers/          ← No partitioning
├── holidays/           ← Partitioned by holiday_type
├── promotions/         ← Partitioned by status
├── sales/              ← Partitioned by sale_date
└── inventory/          ← Partitioned by snapshot_date
```

Each directory contains Delta format files (`part-*.snappy.parquet`) and a `_delta_log/` transaction log.

### Running Tests

```bash
# Run all ingestion tests
pytest tests/test_spark_session.py tests/test_csv_reader.py \
       tests/test_schema_validator.py tests/test_data_quality.py \
       tests/test_data_cleaner.py tests/test_delta_writer.py -v

# Run with coverage
pytest tests/test_spark_session.py tests/test_csv_reader.py \
       tests/test_schema_validator.py tests/test_data_quality.py \
       tests/test_data_cleaner.py tests/test_delta_writer.py \
       -v --cov=src/data_ingestion --cov-report=term-missing
```

### Custom Exception Hierarchy

```
IngestionException
├── DataSourceNotFoundException   – CSV file not found
├── EmptyDatasetException         – CSV has zero data rows
├── SchemaValidationException     – required columns missing
├── DataQualityException          – quality threshold breached
├── DeltaWriteException           – Delta write/read failure
└── SparkSessionException         – Spark session failure
```

### Reading Bronze Tables (Downstream)

The `BronzeLoader` class provides a clean read interface for the next branch (`feature/feature-engineering`):

```python
from src.data_ingestion.bronze_loader import BronzeLoader
from src.common.yaml_loader import load_config

config = load_config("configs/config.yaml")
dataset_config = load_config("configs/dataset_config.yaml")

loader = BronzeLoader(spark, config, dataset_config)
products_df = loader.load("products")
sales_df    = loader.load("sales")

# Or load everything at once
all_tables = loader.load_all()
```
