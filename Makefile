.PHONY: install seed pipeline mlflow serve test lint docker-build docker-run

install:
	uv sync

seed:
	uv run python -m credit_risk.data.seed_db

pipeline:
	uv run python -m credit_risk.pipeline.run_pipeline

mlflow:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

serve:
	uv run uvicorn credit_risk.api.main:app --reload --host 0.0.0.0 --port 8000

test:
	uv run pytest -v

lint:
	uv run ruff check src tests

docker-build:
	docker build -t credit-risk-mlops:latest .

docker-run:
	docker run --rm -p 8000:8000 credit-risk-mlops:latest
