"""Configuration settings for the e-commerce data pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DATA_DIR: Final[Path] = PROJECT_ROOT / "data"
RAW_DATA_DIR: Final[Path] = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Final[Path] = DATA_DIR / "processed"
NOTEBOOKS_DIR: Final[Path] = PROJECT_ROOT / "notebooks"
TESTS_DIR: Final[Path] = PROJECT_ROOT / "tests"

DEFAULT_SEED: Final[int] = 42
DEFAULT_CUSTOMER_COUNT: Final[int] = 100
DEFAULT_PRODUCT_COUNT: Final[int] = 50
DEFAULT_ORDER_COUNT: Final[int] = 500
