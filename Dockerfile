FROM python:3.12-slim AS training

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/

RUN uv sync --locked --no-dev --no-editable

ENTRYPOINT ["mlops-homework"]

CMD ["--epochs", "20", "--output-dir", "/app/artifacts"]

# Keep Airflow and PyTorch in separate Python environments.
FROM apache/airflow:3.4.1-python3.12 AS airflow
COPY --from=training /app/.venv /app/.venv

# Preserve the default image for training, MLflow and CI.
FROM training AS default
