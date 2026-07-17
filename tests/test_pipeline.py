import os
import shutil
import tempfile
import unittest

from src.data_generator import generate_ecommerce_data
from src.spark_analytics import analyze_data


class EcommercePipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp(prefix="ecommerce_test_", dir=".")
        self.raw_dir = os.path.join(self.temp_dir, "raw")
        self.processed_dir = os.path.join(self.temp_dir, "processed")
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_generate_ecommerce_data_creates_expected_files(self) -> None:
        output_paths = generate_ecommerce_data(
            output_dir=self.raw_dir,
            customer_count=10,
            product_count=10,
            order_count=20,
            seed=42,
        )

        self.assertEqual(3, len(output_paths))
        for path in output_paths:
            self.assertTrue(os.path.exists(path))

    def test_analyze_data_writes_summary(self) -> None:
        generate_ecommerce_data(
            output_dir=self.raw_dir,
            customer_count=20,
            product_count=10,
            order_count=50,
            seed=7,
        )
        summary_path = analyze_data(
            raw_dir=self.raw_dir,
            output_dir=self.processed_dir,
            app_name="test_pipeline",
        )

        self.assertTrue(os.path.exists(summary_path))
        with open(summary_path, "r", encoding="utf-8") as handle:
            content = handle.read()
        self.assertIn("top_categories", content)


if __name__ == "__main__":
    unittest.main()
