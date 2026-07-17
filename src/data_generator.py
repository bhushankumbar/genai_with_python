"""Synthetic e-commerce data generator using Faker, NumPy, and tqdm."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class SyntheticDataGenerator:
    """Generate fake customer, product, and order data for analytics workflows."""

    def __init__(self, seed: int = 42) -> None:
        """Initialize the generator with a deterministic seed."""
        self.seed = seed
        self.fake = Faker()
        self.fake.seed_instance(seed)
        self.rng = np.random.default_rng(seed)

    def generate_customers(self, count: int = 100_000) -> pd.DataFrame:
        """Generate a customer DataFrame with demographic and registration fields."""
        logger.info("Generating %s customers", count)
        ages = np.clip(self.rng.normal(loc=35.0, scale=10.0, size=count).round().astype(int), 18, 80)

        customers: list[dict[str, Any]] = []
        for index in tqdm(range(count), desc="Customers", unit="row"):
            registration_date = self.fake.date_between(start_date="-5y", end_date="today")
            customers.append(
                {
                    "customer_id": f"C{index + 1:06d}",
                    "name": self.fake.name(),
                    "email": self.fake.email(),
                    "age": int(ages[index]),
                    "city": self.fake.city(),
                    "country": self.fake.country(),
                    "registration_date": pd.Timestamp(registration_date),
                }
            )

        return pd.DataFrame(customers)

    def generate_products(self, count: int = 10_000) -> pd.DataFrame:
        """Generate a product DataFrame with pricing, inventory, and ratings."""
        logger.info("Generating %s products", count)
        categories = ["Electronics", "Clothing", "Home", "Sports", "Books"]
        products: list[dict[str, Any]] = []
        for index in tqdm(range(count), desc="Products", unit="row"):
            products.append(
                {
                    "product_id": f"P{index + 1:06d}",
                    "name": self.fake.catch_phrase(),
                    "category": self.rng.choice(categories),
                    "price": round(float(self.rng.uniform(10.0, 500.0)), 2),
                    "stock": int(self.rng.integers(0, 500)),
                    "rating": int(self.rng.integers(1, 6)),
                }
            )

        return pd.DataFrame(products)

    def _build_customer_order_weights(self, customer_count: int) -> np.ndarray:
        """Create a skewed weight distribution where a small customer segment dominates orders."""
        weights = np.random.default_rng(self.seed + 1).pareto(a=1.0, size=customer_count)
        weights = np.maximum(weights, 1.0)
        top_share = max(1, int(customer_count * 0.2))
        weights[:top_share] *= 20.0
        weights = weights / weights.sum()
        return weights

    def generate_orders(
        self,
        count: int = 1_000_000,
        customer_ids: list[str] | None = None,
        product_ids: list[str] | None = None,
    ) -> pd.DataFrame:
        """Generate an order DataFrame using a Pareto-based customer-order skew."""
        if customer_ids is None:
            raise ValueError("customer_ids must be provided for order generation")
        if product_ids is None:
            raise ValueError("product_ids must be provided for order generation")

        logger.info("Generating %s orders with Pareto customer skew", count)
        weights = self._build_customer_order_weights(len(customer_ids))
        order_dates = [
            pd.Timestamp(self.fake.date_between(start_date="-2y", end_date="today"))
            for _ in range(count)
        ]

        sampled_customer_ids = np.random.default_rng(self.seed + 2).choice(customer_ids, size=count, p=weights)
        sampled_product_ids = np.random.default_rng(self.seed + 3).choice(product_ids, size=count)
        quantities = np.random.default_rng(self.seed + 4).integers(1, 11, size=count)

        orders: list[dict[str, Any]] = []
        for index in tqdm(range(count), desc="Orders", unit="row"):
            orders.append(
                {
                    "order_id": f"O{index + 1:08d}",
                    "customer_id": sampled_customer_ids[index],
                    "product_id": sampled_product_ids[index],
                    "quantity": int(quantities[index]),
                    "order_date": order_dates[index],
                }
            )

        return pd.DataFrame(orders)

    def generate_dataset(
        self,
        customer_count: int = 100_000,
        product_count: int = 10_000,
        order_count: int = 1_000_000,
    ) -> dict[str, pd.DataFrame]:
        """Generate all three synthetic e-commerce data tables."""
        customers = self.generate_customers(customer_count)
        products = self.generate_products(product_count)
        customer_ids = customers["customer_id"].tolist()
        product_ids = products["product_id"].tolist()
        orders = self.generate_orders(order_count, customer_ids=customer_ids, product_ids=product_ids)
        logger.info("Finished generating synthetic e-commerce dataset")
        return {"customers": customers, "products": products, "orders": orders}


if __name__ == "__main__":
    generator = SyntheticDataGenerator(seed=42)
    dataset = generator.generate_dataset(customer_count=1_000, product_count=200, order_count=5_000)
    print(dataset["customers"].head())
    print(dataset["products"].head())
    print(dataset["orders"].head())
