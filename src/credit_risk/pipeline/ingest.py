"""SQL-based feature extraction and data validation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from credit_risk.config import ALL_FEATURES, DB_PATH, FEATURES_SQL_PATH, TARGET_COLUMN


def extract_features(
    db_path: Path = DB_PATH,
    sql_path: Path = FEATURES_SQL_PATH,
) -> pd.DataFrame:
    """Execute the feature engineering SQL query against SQLite and validate output."""
    if not db_path.exists():
        raise FileNotFoundError(
            f"Database not found at {db_path}. Run seed_db first."
        )

    query = sql_path.read_text(encoding="utf-8")
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(query, conn)

    validate_dataset(df)
    return df


def validate_dataset(df: pd.DataFrame) -> None:
    """Basic data quality checks before model training."""
    expected_columns = set(ALL_FEATURES + [TARGET_COLUMN])
    missing_cols = expected_columns - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    if df.empty:
        raise ValueError("Extracted dataset is empty.")

    null_counts = df[ALL_FEATURES + [TARGET_COLUMN]].isna().sum()
    cols_with_nulls = null_counts[null_counts > 0]
    if not cols_with_nulls.empty:
        raise ValueError(f"Null values detected in columns: {cols_with_nulls.to_dict()}")

    if df[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Target column must contain both classes (0 and 1).")
