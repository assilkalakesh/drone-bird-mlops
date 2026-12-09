
# Slim production image for the Drone vs Bird service (CPU only).
# Model files, datasets and secrets are provided at runtime, not copied into the image.

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install dependencies.
COPY requirements.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

RUN pip install -r requirements.txt

# Preserve the app package structure.
COPY app/ ./app/

# Run as a non-root user.
RUN useradd --create-home --uid 10001 appuser \
 && mkdir -p /models \
 && chown -R appuser:appuser /app /models

USER appuser

# Runtime configuration.
ENV PORT=8000 \
    MODEL_PATH=/models/model.pt \
    OOD_PATH=/models/ood_stats.pt \
    MODEL_VERSION=local-dev

EXPOSE 8000

# Readiness check: healthy only when the model is loaded.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/ready' % os.environ.get('PORT','8000'))"]

# Start the API using the app package.
CMD ["sh", "-c", "exec uvicorn --app-dir app api:app --host 0.0.0.0 --port ${PORT}"]
