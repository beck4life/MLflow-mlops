"""FastAPI service for real-time Credit Risk scoring and basic monitoring."""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from credit_risk.api.schemas import LoanApplication, PredictionResponse
from credit_risk.config import ALL_FEATURES, DB_PATH, METADATA_PATH, MODEL_PATH
from credit_risk.data.seed_db import init_db


class ModelState:
    """In-memory holder for the loaded model and metadata."""

    def __init__(self) -> None:
        self.model: Any = None
        self.metadata: dict[str, Any] = {}
        self.db_path: Path = DB_PATH

    def load(
        self,
        model_path: Path = MODEL_PATH,
        metadata_path: Path = METADATA_PATH,
        db_path: Path = DB_PATH,
    ) -> None:
        self.db_path = db_path
        init_db(db_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run the training pipeline first."
            )
        self.model = joblib.load(model_path)
        if metadata_path.exists():
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        else:
            self.metadata = {"model_version": "unknown"}


state = ModelState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if state.model is None and MODEL_PATH.exists():
        state.load()
    yield


app = FastAPI(
    title="Credit Risk MLOps API",
    description="Servicio de inferencia en tiempo real para riesgo de impago bancario.",
    version="0.1.0",
    lifespan=lifespan,
)


def classify_risk(probability: float) -> tuple[str, str]:
    """Translate raw default probability into banking risk bands and actions."""
    if probability < 0.25:
        return "LOW", "APPROVE"
    if probability < 0.55:
        return "MEDIUM", "MANUAL_REVIEW"
    return "HIGH", "REJECT"


def build_feature_frame(application: LoanApplication) -> pd.DataFrame:
    """Compute derived ratios matching features.sql and assemble input DataFrame."""
    record = application.model_dump()
    record["debt_to_income_ratio"] = round(
        record["existing_debt"] / record["annual_income"], 4
    )
    record["loan_to_income_ratio"] = round(
        record["loan_amount"] / record["annual_income"], 4
    )
    return pd.DataFrame([record])[ALL_FEATURES]


def log_prediction(
    db_path: Path,
    model_version: str,
    probability: float,
    risk_band: str,
    approved: bool,
    latency_ms: float,
    payload: dict[str, Any],
) -> None:
    """Persist inference telemetry to SQLite for auditability and drift monitoring."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (
                predicted_at, model_version, probability,
                risk_band, approved, latency_ms, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(UTC).isoformat(),
                model_version,
                probability,
                risk_band,
                int(approved),
                latency_ms,
                json.dumps(payload),
            ),
        )
        conn.commit()


@app.get("/health")
def health() -> dict[str, Any]:
    """Readiness probe for container orchestrators (ECS/Kubernetes/Docker)."""
    return {
        "status": "ok" if state.model is not None else "model_not_loaded",
        "model_loaded": state.model is not None,
        "model_version": state.metadata.get("model_version", "none"),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return metadata and training metrics of the currently served model."""
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return state.metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication) -> PredictionResponse:
    """Score a loan application and log inference telemetry."""
    if state.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Run `make pipeline` before starting the API.",
        )

    start = time.perf_counter()
    features_df = build_feature_frame(application)
    probability = round(float(state.model.predict_proba(features_df)[0, 1]), 4)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    risk_band, decision = classify_risk(probability)
    model_version = str(state.metadata.get("model_version", "unknown"))

    log_prediction(
        db_path=state.db_path,
        model_version=model_version,
        probability=probability,
        risk_band=risk_band,
        approved=(decision == "APPROVE"),
        latency_ms=latency_ms,
        payload=application.model_dump(),
    )

    return PredictionResponse(
        default_probability=probability,
        risk_band=risk_band,
        recommended_decision=decision,
        model_version=model_version,
        latency_ms=latency_ms,
    )


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    """Basic production monitoring summary from logged predictions."""
    init_db(state.db_path)
    with sqlite3.connect(state.db_path) as conn:
        total, avg_prob, avg_latency = conn.execute(
            """
            SELECT COUNT(*), COALESCE(AVG(probability), 0.0), COALESCE(AVG(latency_ms), 0.0)
            FROM prediction_logs
            """
        ).fetchone()
        band_rows = conn.execute(
            "SELECT risk_band, COUNT(*) FROM prediction_logs GROUP BY risk_band"
        ).fetchall()

    return {
        "total_predictions": total,
        "avg_default_probability": round(float(avg_prob), 4),
        "avg_latency_ms": round(float(avg_latency), 2),
        "risk_band_distribution": {band: count for band, count in band_rows},
    }
