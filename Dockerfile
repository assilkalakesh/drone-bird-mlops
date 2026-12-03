# Slim production image for the Drone vs Bird service (CPU only).
# The model files, datasets and secrets are NOT copied into the image:
# they are provided at runtime (volume or MLflow registry) through environment variables.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first, so Docker caches this layer when only the code changes.
# CPU-only PyTorch is much smaller than the default CUDA build.
COPY requirements.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# Application code only.
COPY inference.py api.py ./
COPY static ./static

# Run as a non-root user.
RUN useradd --create-home --uid 10001 appuser \
 && mkdir -p /models \
 && chown -R appuser:appuser /app /models
USER appuser

# Runtime configuration (twelve-factor): override with `docker run -e ...` or the platform settings.
ENV PORT=8000 \
    MODEL_PATH=/models/model.pt \
    OOD_PATH=/models/ood_stats.pt \
    MODEL_VERSION=local-dev

EXPOSE 8000

# Healthy only when the model is loaded and the service answers /ready.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/ready' % os.environ.get('PORT','8000'))"]

# Platforms such as Render or Cloud Run give the port in $PORT.
CMD ["sh", "-c", "exec uvicorn api:app --host 0.0.0.0 --port ${PORT}"]
