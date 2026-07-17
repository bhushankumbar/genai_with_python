"""PySpark analytics for synthetic e-commerce data."""

from __future__ import annotations


import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR
from src.data_generator import SyntheticDataGenerator

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class SalesAnalytics:
    """Run common sales analytics over synthetic e-commerce data."""

    def __init__(self, spark: SparkSession) -> None:
        """Store the Spark session used for all analytics operations."""
        self.spark = spark

    def _load_or_create_data(self, raw_dir: Path) -> tuple[DataFrame, DataFrame, DataFrame]:
        """Load parquet files or create them from generated data if missing."""
        raw_dir.mkdir(parents=True, exist_ok=True)
        customer_path = raw_dir / "customers.parquet"
        product_path = raw_dir / "products.parquet"
        order_path = raw_dir / "orders.parquet"

        if all(path.exists() for path in [customer_path, product_path, order_path]):
            customers_df = self.spark.read.parquet(str(customer_path))
            products_df = self.spark.read.parquet(str(product_path))
            orders_df = self.spark.read.parquet(str(order_path))
            return customers_df, products_df, orders_df

        logger.info("Parquet files not found in %s; creating them from synthetic data", raw_dir)
        generator = SyntheticDataGenerator(seed=42)
        dataset = generator.generate_dataset(customer_count=1000, product_count=200, order_count=5000)

        customers_df = self.spark.createDataFrame(dataset["customers"])
        products_df = self.spark.createDataFrame(dataset["products"])
        orders_df = self.spark.createDataFrame(dataset["orders"])

        customers_df.write.mode("overwrite").parquet(str(customer_path))
        products_df.write.mode("overwrite").parquet(str(product_path))
        orders_df.write.mode("overwrite").parquet(str(order_path))

        return customers_df, products_df, orders_df

    def top_customers(self, limit: int = 10) -> DataFrame:
        """Return the customers with the highest total quantities ordered."""
        customers_df, _, orders_df = self._load_or_create_data(RAW_DATA_DIR)
        return (
            orders_df.join(customers_df, "customer_id")
            .groupBy("customer_id", "name")
            .agg(F.sum("quantity").alias("total_quantity"))
            .orderBy(F.desc("total_quantity"))
            .limit(limit)
        )

    def sales_by_category(self) -> DataFrame:
        """Return sales totals grouped by product category."""
        _, products_df, orders_df = self._load_or_create_data(RAW_DATA_DIR)
        return (
            orders_df.join(products_df, "product_id")
            .withColumn("revenue", F.col("quantity") * F.col("price"))
            .groupBy("category")
            .agg(F.sum("revenue").alias("total_revenue"))
            .orderBy(F.desc("total_revenue"))
        )

    def monthly_trends(self) -> DataFrame:
        """Return monthly sales trends by order month."""
        _, products_df, orders_df = self._load_or_create_data(RAW_DATA_DIR)
        return (
            orders_df.join(products_df, "product_id")
            .withColumn("revenue", F.col("quantity") * F.col("price"))
            .withColumn("order_month", F.date_format(F.col("order_date"), "yyyy-MM"))
            .groupBy("order_month")
            .agg(F.sum("revenue").alias("monthly_revenue"))
            .orderBy("order_month")
        )


def _load_json_files(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load customer, product, and order JSON files into pandas DataFrames."""
    customers_df = pd.read_json(raw_dir / "customers.json")
    products_df = pd.read_json(raw_dir / "products.json")
    orders_df = pd.read_json(raw_dir / "orders.json")
    return customers_df, products_df, orders_df


def _ensure_raw_data(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create raw data files from the synthetic generator when they are missing."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    required_files = [raw_dir / "customers.json", raw_dir / "products.json", raw_dir / "orders.json"]

    if all(path.exists() for path in required_files):
        return _load_json_files(raw_dir)

    logger.info("Generating sample raw data in %s", raw_dir)
    generator = SyntheticDataGenerator(seed=42)
    dataset = generator.generate_dataset(customer_count=1000, product_count=200, order_count=5000)

    dataset["customers"].to_json(raw_dir / "customers.json", orient="records", indent=2)
    dataset["products"].to_json(raw_dir / "products.json", orient="records", indent=2)
    dataset["orders"].to_json(raw_dir / "orders.json", orient="records", indent=2)

    return dataset["customers"], dataset["products"], dataset["orders"]


def _analyze_with_pandas(raw_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Create summary analytics using pandas when Spark is unavailable."""
    customers_df, products_df, orders_df = _ensure_raw_data(raw_dir)

    joined_df = orders_df.merge(customers_df, on="customer_id", how="left").merge(products_df, on="product_id", how="left")
    joined_df["revenue"] = joined_df["quantity"] * joined_df["price"]
    joined_df["customer_segment"] = pd.cut(
        joined_df["age"],
        bins=[0, 25, 40, 60, 100],
        labels=["Young", "Adult", "Middle_Aged", "Senior"],
        include_lowest=True,
    )

    summary_df = (
        joined_df.groupby(["category", "customer_segment"], as_index=False)
        .agg(revenue=("revenue", "sum"), order_count=("order_id", "nunique"))
        .sort_values("revenue", ascending=False)
    )
    top_categories = (
        joined_df.groupby("category", as_index=False)
        .agg(revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
        .head(5)
    )

    summary_output_dir = output_dir / "analytics_summary"
    summary_output_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_json(summary_output_dir / "summary.json", orient="records", indent=2)

    report_path = output_dir / "analytics_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "top_categories": top_categories.to_dict(orient="records"),
                "summary": summary_df.to_dict(orient="records"),
            },
            handle,
            indent=2,
        )
    return {"report_path": str(report_path), "summary": summary_df.to_dict(orient="records")}


def analyze_data(raw_dir: str | Path = RAW_DATA_DIR, output_dir: str | Path = PROCESSED_DATA_DIR, app_name: str = "ecommerce-pipeline") -> str:
    """Create a summary report of top revenue categories and customer segments."""
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from pyspark.sql import SparkSession
        from pyspark.sql import functions as F

        spark = SparkSession.builder.appName(app_name).master("local[*]").getOrCreate()
        spark.sparkContext.setLogLevel("WARN")

        customers_df = spark.read.option("multiline", True).json(str(raw_dir / "customers.json"))
        products_df = spark.read.option("multiline", True).json(str(raw_dir / "products.json"))
        orders_df = spark.read.option("multiline", True).json(str(raw_dir / "orders.json"))

        joined_df = orders_df.join(customers_df, "customer_id").join(products_df, "product_id")
        summary_df = (
            joined_df.groupBy("category", "segment")
            .agg(F.sum("total_amount").alias("revenue"), F.countDistinct("order_id").alias("order_count"))
            .orderBy(F.desc("revenue"))
        )

        summary_output_dir = output_dir / "analytics_summary"
        summary_output_dir.mkdir(parents=True, exist_ok=True)
        summary_df.write.mode("overwrite").json(str(summary_output_dir))

        top_categories = (
            joined_df.groupBy("category")
            .agg(F.sum("total_amount").alias("revenue"))
            .orderBy(F.desc("revenue"))
            .limit(5)
            .toPandas()
        )

        report_path = output_dir / "analytics_report.json"
        with report_path.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "top_categories": top_categories.to_dict(orient="records"),
                    "summary": summary_df.toPandas().to_dict(orient="records"),
                },
                handle,
                indent=2,
            )

        spark.stop()
        logger.info("Analytics report written to %s", report_path)
        return str(report_path)
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.warning("PySpark analysis unavailable, falling back to pandas: %s", exc)
        result = _analyze_with_pandas(raw_dir, output_dir)
        logger.info("Analytics report written to %s", result["report_path"])
        return result["report_path"]


if __name__ == "__main__":
    analyze_data()
