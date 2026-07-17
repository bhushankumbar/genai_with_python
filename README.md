# E-commerce Data Pipeline with Python and PySpark

This project generates realistic fake e-commerce data for customers, products, and orders, then analyzes the data with PySpark to uncover business insights such as high-revenue categories and customer segments.

## Project structure

```text
.
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_generator.py
│   └── spark_analytics.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Generate the synthetic data:

```bash
python -m src.data_generator
```

4. Run the PySpark analysis:

```bash
python -m src.spark_analytics
```

5. Run the tests:

```bash
python -m unittest discover -s tests -v
```

## Features

- Fake customer, product, and order generation
- Structured JSON outputs for raw data
- PySpark aggregation and summary reporting
- Logging for debugging and traceability
