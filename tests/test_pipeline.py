"""Integration tests for SQL feature extraction and MLflow training quality gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from credit_risk.config import ALL_FEATURES, TARGET_COLUMN
from credit_risk.data.seed_db import seed_database
from credit_risk.pipeline.ingest import extract_features
from credit_risk.pipeline.train import train_and_select


def test_sql_feature_extraction(tmp_path: Path) -> None:
    db_path = tmp_path / "test_bank.db"
    count = seed_database(db_path=db_path, n_samples=400, force=True)
    assert count == 400

    df = extract_features(db_path=db_path)
    assert len(df) == 400
    for col in ALL_FEATURES + [TARGET_COLUMN]:
        assert col in df.columns
    assert (df["debt_to_income_ratio"] >= 0).all()
    assert (df["loan_to_income_ratio"] > 0).all()


def test_train_and_promote_model(tmp_path: Path) -> None:
    db_path = tmp_path / "test_bank.db"
    seed_database(db_path=db_path, n_samples=600, force=True)
    df = extract_features(db_path=db_path)

    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    result = train_and_select(
        df=df,
        tracking_uri=tracking_uri,
        experiment_name="test-credit-risk",
        model_path=model_path,
        metadata_path=metadata_path,
        min_roc_auc=0.70,
    )

    assert result.promoted is True
    assert result.metrics["roc_auc"] >= 0.70
    assert model_path.exists()
    assert metadata_path.exists()


def test_quality_gate_rejects_below_threshold(tmp_path: Path) -> None:
    db_path = tmp_path / "test_bank.db"
    seed_database(db_path=db_path, n_samples=400, force=True)
    df = extract_features(db_path=db_path)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    with pytest.raises(ValueError, match="Quality gate failed"):
        train_and_select(
            df=df,
            tracking_uri=tracking_uri,
            experiment_name="test-quality-gate",
            model_path=tmp_path / "model.joblib",
            metadata_path=tmp_path / "metadata.json",
            min_roc_auc=0.999,
        )
