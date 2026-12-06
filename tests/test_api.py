"""API tests for /health, /model-info, /predict, and /metrics."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.main import app, state
from credit_risk.data.seed_db import seed_database
from credit_risk.pipeline.ingest import extract_features
from credit_risk.pipeline.train import train_and_select


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    db_path = tmp_path / "api_test.db"
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "metadata.json"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"

    seed_database(db_path=db_path, n_samples=500, force=True)
    df = extract_features(db_path=db_path)
    train_and_select(
        df=df,
        tracking_uri=tracking_uri,
        experiment_name="test-api",
        model_path=model_path,
        metadata_path=metadata_path,
        min_roc_auc=0.70,
    )

    state.load(model_path=model_path, metadata_path=metadata_path, db_path=db_path)
    return TestClient(app)


def test_health_and_model_info(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True

    info = client.get("/model-info")
    assert info.status_code == 200
    assert "metrics" in info.json()
    assert "roc_auc" in info.json()["metrics"]


def test_predict_and_metrics_logging(client: TestClient) -> None:
    low_risk_payload = {
        "age": 42,
        "annual_income": 120000.0,
        "credit_score": 800,
        "employment_years": 12,
        "existing_debt": 5000.0,
        "loan_amount": 15000.0,
        "loan_term_months": 36,
        "interest_rate": 7.5,
        "num_previous_defaults": 0,
        "loan_purpose": "home_improvement",
        "home_ownership": "OWN",
    }
    resp = client.post("/predict", json=low_risk_payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["default_probability"] <= 1.0
    assert data["risk_band"] in {"LOW", "MEDIUM", "HIGH"}
    assert data["recommended_decision"] in {"APPROVE", "MANUAL_REVIEW", "REJECT"}

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert metrics_resp.json()["total_predictions"] == 1


def test_predict_rejects_invalid_credit_score(client: TestClient) -> None:
    invalid_payload = {
        "age": 30,
        "annual_income": 50000.0,
        "credit_score": 999,  # Invalid: max is 850
        "employment_years": 4,
        "existing_debt": 5000.0,
        "loan_amount": 10000.0,
        "loan_term_months": 24,
        "interest_rate": 11.0,
        "num_previous_defaults": 0,
        "loan_purpose": "personal",
        "home_ownership": "RENT",
    }
    resp = client.post("/predict", json=invalid_payload)
    assert resp.status_code == 422
