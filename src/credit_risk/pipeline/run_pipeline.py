"""End-to-end training pipeline entrypoint: seed -> SQL ingest -> train & promote."""

from __future__ import annotations

from credit_risk.config import DB_PATH
from credit_risk.data.seed_db import seed_database
from credit_risk.pipeline.ingest import extract_features
from credit_risk.pipeline.train import TrainingResult, train_and_select


def run_end_to_end(force_seed: bool = False) -> TrainingResult:
    """Execute the full MLOps training pipeline."""
    n_rows = seed_database(db_path=DB_PATH, force=force_seed)
    print(f"[1/3] Database ready ({n_rows} loans in {DB_PATH})")

    df = extract_features(db_path=DB_PATH)
    print(
        f"[2/3] Extracted {len(df)} validated rows via SQL "
        f"(default rate: {df['defaulted'].mean():.2%})"
    )

    result = train_and_select(df)
    print(
        f"[3/3] Promoted '{result.model_name}' "
        f"(ROC-AUC={result.metrics['roc_auc']}, F1={result.metrics['f1']}) "
        f"-> {result.model_path}"
    )
    return result


if __name__ == "__main__":
    run_end_to_end()
