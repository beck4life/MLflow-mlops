FROM python:3.12-slim

WORKDIR /app

# Install uv for fast, reproducible installs
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml ./
COPY src ./src

RUN uv sync --no-dev

# Train a baseline model during build so the container is immediately ready to serve
RUN uv run python -m credit_risk.pipeline.run_pipeline

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uv", "run", "uvicorn", "credit_risk.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
