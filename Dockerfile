# Lean production inference container (ONNX Runtime only — no heavy PyTorch dependency)
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VISION_INSPECT_MODEL_PATH=/app/artifacts/models/best_int8.onnx \
    VISION_INSPECT_DEVICE=cpu

# System libs required by OpenCV headless & ONNX Runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs

# Install serving dependencies only (fast, lightweight container)
RUN pip install --upgrade pip && pip install .

# Copy pre-exported ONNX model artifacts
COPY artifacts ./artifacts

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD sh -c 'curl -f http://localhost:${PORT:-8000}/ready || exit 1'

CMD ["sh", "-c", "uvicorn vision_inspect.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
