"""
src/data_generation/generate_sales.py
======================================
Synthetic sales transaction generator.

Produces a high-volume transactional dataset that links products, stores, and
customers.  Each row represents a single line-item sale (one product per
transaction record) with realistic pricing, discounting, tax, and channel
attribution.

Dependencies
------------
``SalesGenerator`` requires pre-generated DataFrames from:
    * ProductGenerator  → for valid product_id values and unit prices
    * StoreGenerator    → for valid store_id values
    * CustomerGenerator → for valid customer_id values

Pass these DataFrames via ``set_reference_data()`` *before* calling
``generate()``.

Schema
------
sale_id              – unique surrogate key  (SAL-000001 …)
product_id           – FK → products.product_id
store_id             – FK → stores.store_id
customer_id          – FK → customers.customer_id
sale_date            – date of the transaction (within configured range)
quantity             – units sold (>= 1)
unit_price_at_sale   – price per unit at time of sale
discount_rate        – fractional discount (0.0 – 0.40)
discount_amount      – unit_price_at_sale * quantity * discount_rate
gross_amount         – unit_price_at_sale * quantity
net_amount           – gross_amount - discount_amount
tax_amount           – net_amount * 0.08  (8 % placeholder tax)
total_amount         – net_amount + tax_amount
payment_method       – Cash | Credit Card | Debit Card | Mobile Pay | Gift Card
channel              – In-Store | Online | Mobile App | Phone
is_return            – boolean; True for ~5% of rows
status               – Completed | Returned | Cancelled | Pending
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from src.data_generation.base_generator import BaseGenerator
from src.common.yaml_loader import ConfigLoader
from configs.constants import Columns

_TAX_RATE = 0.08  # placeholder flat tax rate


class SalesGenerator(BaseGenerator):
    """
    Generates the synthetic sales transaction dataset.

    Parameters
    ----------
    config : ConfigLoader
        Loaded ``config.yaml``.
    dataset_config : ConfigLoader
        Loaded ``dataset_config.yaml``.
    """

    def __init__(self, config: ConfigLoader, dataset_config: ConfigLoader) -> None:
        super().__init__(config, dataset_config)
        self._num_sales: int = self._config.get(
            "data_generation.num_sales", default=100_000
        )
        self._output_filename: str = self._config.get(
            "output_files.sales", default="sales.csv"
        )
        self._start_date: str = self._config.get(
            "date_range.start_date", default="2022-01-01"
        )
        self._end_date: str = self._config.get(
            "date_range.end_date", default="2024-12-31"
        )

        # Reference DataFrames – injected before generate()
        self._products_df: Optional[pd.DataFrame] = None
        self._stores_df: Optional[pd.DataFrame] = None
        self._customers_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Reference data injection
    # ------------------------------------------------------------------

    def set_reference_data(
        self,
        products_df: pd.DataFrame,
        stores_df: pd.DataFrame,
        customers_df: pd.DataFrame,
    ) -> None:
        """
        Provide pre-generated reference DataFrames for FK sampling.

        Parameters
        ----------
        products_df : pd.DataFrame
            Generated products dataset (must have product_id, unit_price).
        stores_df : pd.DataFrame
            Generated stores dataset (must have store_id).
        customers_df : pd.DataFrame
            Generated customers dataset (must have customer_id).
        """
        self._products_df = products_df
        self._stores_df = stores_df
        self._customers_df = customers_df
        self._logger.debug("Reference data injected into SalesGenerator.")

    # ------------------------------------------------------------------
    # generate
    # ------------------------------------------------------------------

    def generate(self) -> pd.DataFrame:
        """
        Generate the sales transaction dataset.

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        RuntimeError
            If reference data has not been set via ``set_reference_data()``.
        """
        if (
            self._products_df is None
            or self._stores_df is None
            or self._customers_df is None
        ):
            raise RuntimeError(
                "SalesGenerator: call set_reference_data() before generate()."
            )

        self._logger.info("Generating %d sales records …", self._num_sales)

        # Config values
        qty_min: int = self._dataset_config.get(
            "sales.quantity_range.min", default=1
        )
        qty_max: int = self._dataset_config.get(
            "sales.quantity_range.max", default=50
        )
        disc_min: float = self._dataset_config.get(
            "sales.discount_rate_range.min", default=0.0
        )
        disc_max: float = self._dataset_config.get(
            "sales.discount_rate_range.max", default=0.40
        )
        return_rate: float = self._dataset_config.get(
            "sales.return_rate", default=0.05
        )
        payment_methods: List[str] = self._dataset_config.get_required(
            "sales.payment_methods"
        )
        channels: List[str] = self._dataset_config.get_required("sales.channels")
        statuses: List[str] = self._dataset_config.get_required("sales.statuses")

        start = pd.Timestamp(self._start_date)
        end = pd.Timestamp(self._end_date)
        span_days = (end - start).days

        n = self._num_sales

        # --- Foreign keys sampled from reference sets ---
        product_ids: np.ndarray = self._rng.choice(
            self._products_df[Columns.PRODUCT_ID].values, size=n
        )
        store_ids: np.ndarray = self._rng.choice(
            self._stores_df[Columns.STORE_ID].values, size=n
        )
        customer_ids: np.ndarray = self._rng.choice(
            self._customers_df[Columns.CUSTOMER_ID].values, size=n
        )

        # --- Look up unit prices from the product master ---
        price_lookup: dict = dict(
            zip(
                self._products_df[Columns.PRODUCT_ID],
                self._products_df[Columns.UNIT_PRICE],
            )
        )
        unit_prices = np.array([price_lookup[pid] for pid in product_ids])

        # --- Transaction attributes ---
        sale_days = self._rng.integers(0, span_days + 1, size=n)
        sale_dates = [start + pd.Timedelta(days=int(d)) for d in sale_days]

        quantities = self._rng.integers(qty_min, qty_max + 1, size=n)
        discount_rates = np.round(
            self._rng.uniform(disc_min, disc_max, size=n), 4
        )

        gross_amounts = np.round(unit_prices * quantities, 2)
        discount_amounts = np.round(gross_amounts * discount_rates, 2)
        net_amounts = np.round(gross_amounts - discount_amounts, 2)
        tax_amounts = np.round(net_amounts * _TAX_RATE, 2)
        total_amounts = np.round(net_amounts + tax_amounts, 2)

        chosen_payments = self._rng.choice(payment_methods, size=n)
        chosen_channels = self._rng.choice(channels, size=n)

        # Returns flag and status
        is_return = self._rng.random(n) < return_rate
        # Completed is the dominant status; returned/cancelled mirrors is_return
        completed_prob = 1.0 - return_rate - 0.02  # 2% cancelled/pending
        status_weights = []
        for s in statuses:
            if s == "Completed":
                status_weights.append(completed_prob)
            elif s == "Returned":
                status_weights.append(return_rate)
            elif s == "Cancelled":
                status_weights.append(0.01)
            else:
                status_weights.append(0.01)
        chosen_statuses = self._rng.choice(statuses, size=n, p=np.array(status_weights, dtype=float))

        self._df = pd.DataFrame(
            {
                Columns.SALE_ID: [f"SAL-{i:07d}" for i in range(1, n + 1)],
                Columns.PRODUCT_ID: product_ids,
                Columns.STORE_ID: store_ids,
                Columns.CUSTOMER_ID: customer_ids,
                Columns.SALE_DATE: sale_dates,
                Columns.QUANTITY: quantities,
                Columns.UNIT_PRICE_AT_SALE: unit_prices,
                Columns.DISCOUNT_RATE: discount_rates,
                Columns.DISCOUNT_AMOUNT: discount_amounts,
                Columns.GROSS_AMOUNT: gross_amounts,
                Columns.NET_AMOUNT: net_amounts,
                Columns.TAX_AMOUNT: tax_amounts,
                Columns.TOTAL_AMOUNT: total_amounts,
                Columns.PAYMENT_METHOD: chosen_payments,
                Columns.CHANNEL: chosen_channels,
                Columns.IS_RETURN: is_return,
                Columns.STATUS: chosen_statuses,
            }
        )

        self._logger.info(
            "Sales generation complete: %d rows, %d columns.",
            len(self._df),
            len(self._df.columns),
        )
        return self._df

    # ------------------------------------------------------------------
    # validate
    # ------------------------------------------------------------------

    def validate(self) -> bool:
        """
        Validate the sales dataset.

        Checks
        ------
        * No duplicate sale_id
        * No nulls in key columns
        * All product_id / store_id / customer_id values in reference sets
        * quantity > 0
        * total_amount > 0
        * net_amount >= 0
        * discount_rate in [0, 1)

        Returns
        -------
        bool
        """
        self._assert_generated()
        assert self._df is not None
        self._logger.info("Validating sales dataset …")
        passed = True

        passed &= self._check_no_duplicates(Columns.SALE_ID)
        passed &= self._check_no_nulls(
            [
                Columns.SALE_ID,
                Columns.PRODUCT_ID,
                Columns.STORE_ID,
                Columns.CUSTOMER_ID,
                Columns.SALE_DATE,
                Columns.QUANTITY,
                Columns.TOTAL_AMOUNT,
            ]
        )
        passed &= self._check_positive_values(Columns.QUANTITY)
        passed &= self._check_positive_values(Columns.TOTAL_AMOUNT)
        passed &= self._check_non_negative_values(Columns.NET_AMOUNT)
        passed &= self._check_non_negative_values(Columns.DISCOUNT_AMOUNT)

        if self._products_df is not None:
            passed &= self._check_foreign_key(
                Columns.PRODUCT_ID, self._products_df[Columns.PRODUCT_ID]
            )
        if self._stores_df is not None:
            passed &= self._check_foreign_key(
                Columns.STORE_ID, self._stores_df[Columns.STORE_ID]
            )
        if self._customers_df is not None:
            passed &= self._check_foreign_key(
                Columns.CUSTOMER_ID, self._customers_df[Columns.CUSTOMER_ID]
            )

        # Discount rate in [0, 1)
        invalid_disc = (
            (self._df[Columns.DISCOUNT_RATE] < 0)
            | (self._df[Columns.DISCOUNT_RATE] >= 1)
        ).sum()
        if invalid_disc > 0:
            self._logger.error(
                "Discount rate out of [0, 1) for %d row(s).", invalid_disc
            )
            passed = False

        if passed:
            self._logger.info("Sales validation passed. ✓")
        else:
            self._logger.warning("Sales validation completed with issues.")
        return passed

    # ------------------------------------------------------------------
    # save
    # ------------------------------------------------------------------

    def save(self) -> Path:
        """Save sales dataset to ``data/raw/sales.csv``."""
        self._assert_generated()
        self._logger.info("Saving sales dataset → %s", self._output_filename)
        path = self._save_to_csv(self._output_filename)
        self._logger.info("Sales dataset saved: %s", path)
        return path
