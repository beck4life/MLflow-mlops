"""Model training, MLflow tracking, quality gate, and production export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from credit_risk.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    METADATA_PATH,
    MIN_ROC_AUC,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
)


@dataclass
class TrainingResult:
    """Summary of the winning model run."""

    model_name: str
    run_id: str
    metrics: dict[str, float]
    promoted: bool
    model_path: Path
    metadata_path: Path


def build_preprocessor() -> ColumnTransformer:
    """Bundle feature scaling and one-hot encoding inside the sklearn Pipeline."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def get_candidate_models(seed: int = RANDOM_STATE) -> dict[str, Any]:
    """Return candidate estimators to compare in MLflow."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        ),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: Any, y_proba: Any) -> dict[str, float]:
    """Compute classification metrics relevant to banking credit risk."""
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "f1": round(float(f1_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }


def train_and_select(
    df: pd.DataFrame,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    min_roc_auc: float = MIN_ROC_AUC,
    seed: int = RANDOM_STATE,
) -> TrainingResult:
    """Train candidate models, log to MLflow, apply quality gate, and export winner."""
    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=seed,
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    best_score = -1.0
    best_model_name = ""
    best_run_id = ""
    best_metrics: dict[str, float] = {}
    best_pipeline: Pipeline | None = None

    for candidate_name, estimator in get_candidate_models(seed=seed).items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )

        with mlflow.start_run(run_name=candidate_name) as run:
            pipeline.fit(X_train, y_train)
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            y_pred = (y_proba >= 0.5).astype(int)
            metrics = evaluate_predictions(y_test, y_pred, y_proba)

            mlflow.log_params(
                {
                    "candidate": candidate_name,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "default_rate_train": round(float(y_train.mean()), 4),
                    "random_state": seed,
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                input_example=X_test.head(2),
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )

            if metrics["roc_auc"] > best_score:
                best_score = metrics["roc_auc"]
                best_model_name = candidate_name
                best_run_id = run.info.run_id
                best_metrics = metrics
                best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError("No candidate models were trained.")

    promoted = best_score >= min_roc_auc
    if not promoted:
        raise ValueError(
            f"Quality gate failed: best ROC-AUC ({best_score}) < threshold ({min_roc_auc})."
        )

    # Register winning model in MLflow Model Registry
    model_uri = f"runs:/{best_run_id}/model"
    registered = mlflow.register_model(model_uri=model_uri, name=MLFLOW_MODEL_NAME)

    # Export production artifact + metadata for lightweight FastAPI serving
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    metadata = {
        "model_name": MLFLOW_MODEL_NAME,
        "model_version": str(registered.version),
        "algorithm": best_model_name,
        "mlflow_run_id": best_run_id,
        "metrics": best_metrics,
        "quality_gate_min_roc_auc": min_roc_auc,
        "features": ALL_FEATURES,
        "trained_at": datetime.now(UTC).isoformat(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return TrainingResult(
        model_name=best_model_name,
        run_id=best_run_id,
        metrics=best_metrics,
        promoted=promoted,
        model_path=model_path,
        metadata_path=metadata_path,
    )
