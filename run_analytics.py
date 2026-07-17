"""Run the e-commerce analytics workflow against parquet data."""

from __future__ import annotations

import time
from pathlib import Path

from pyspark.sql import SparkSession

from src.spark_analytics import SalesAnalytics


def main() -> None:
    """Create a Spark session, run analytics methods, and print their results."""
    spark = SparkSession.builder.appName("ecommerce-analytics").master("local[*]").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    analytics = SalesAnalytics(spark)
    raw_dir = Path("data/raw")
    raw_dir.mkdir(parents=True, exist_ok=True)

    operations = [
        ("top_customers", lambda: analytics.top_customers(limit=10)),
        ("sales_by_category", lambda: analytics.sales_by_category()),
        ("monthly_trends", lambda: analytics.monthly_trends()),
    ]

    for name, operation in operations:
        start_time = time.perf_counter()
        result = operation()
        elapsed = time.perf_counter() - start_time
        print(f"\n=== {name.upper()} ===")
        result.show(truncate=False)
        print(f"Execution time: {elapsed:.3f} seconds")

    spark.stop()


if __name__ == "__main__":
    main()
