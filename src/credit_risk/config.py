"""Centralized configuration for the Credit Risk MLOps PoC."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", BASE_DIR / "artifacts"))

DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "bank_credit.db"))
FEATURES_SQL_PATH = Path(__file__).resolve().parent / "data" / "features.sql"

MODEL_PATH = Path(os.getenv("MODEL_PATH", ARTIFACTS_DIR / "model.joblib"))
METADATA_PATH = Path(os.getenv("METADATA_PATH", ARTIFACTS_DIR / "model_metadata.json"))

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}",
)
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "credit-risk-default")
MLFLOW_MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "credit-risk-classifier")

# Quality gate: minimum ROC-AUC required to promote a trained model to production
MIN_ROC_AUC = float(os.getenv("MIN_ROC_AUC", "0.75"))
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))

NUMERIC_FEATURES = [
    "age",
    "annual_income",
    "credit_score",
    "employment_years",
    "existing_debt",
    "loan_amount",
    "loan_term_months",
    "interest_rate",
    "debt_to_income_ratio",
    "loan_to_income_ratio",
    "num_previous_defaults",
]

CATEGORICAL_FEATURES = [
    "loan_purpose",
    "home_ownership",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "defaulted"
