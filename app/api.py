"""FastAPI service for the Drone vs Bird classifier.

Run locally: uvicorn app.api:app --port 8000      then open http://127.0.0.1:8000
Endpoints:     GET /            web page (upload an image)
               POST /predict    multipart file -> JSON prediction
               GET /health      liveness (the process is up)
               GET /ready       readiness (200 only when the model can serve predictions)
               GET /model-info  which model is loaded
"""
import io
import logging
import os
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

from app import inference

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("dronebird")

MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", 5)) * 1024 * 1024
MIN_SIDE = 16
MODEL_VERSION = inference.MODEL_VERSION   # later: the MLflow registry version
Image.MAX_IMAGE_PIXELS = 50_000_000                            # protects against decompression bombs

app = FastAPI(title="Drone vs Bird Classifier")
INDEX = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(INDEX)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if (
        getattr(inference, "MODEL", None) is None
        or getattr(inference, "TRANSFORM", None) is None
        or getattr(inference, "OOD", None) is None
        or not getattr(inference, "MODEL_METADATA", None)
    ):
        raise HTTPException(status_code=503, detail="model not ready")

    return {
        "status": "ready",
        "model_version": inference.MODEL_VERSION,
    }


@app.get("/model-info")
def model_info():
    return {
        **inference.MODEL_METADATA,
        **inference.INFO,
        "feature_check": inference.OOD is not None,
        "min_confidence": inference.MIN_CONFIDENCE,
        "ood_margin": inference.OOD_MARGIN,
    }


@app.post("/predict")
def predict(file: UploadFile = File(...)):
    start = time.perf_counter()
    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large (max {MAX_BYTES // 1024 // 1024} MB).")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise HTTPException(status_code=400, detail="The file is not a valid image.")
    if min(img.size) < MIN_SIDE:
        raise HTTPException(status_code=422, detail=f"Image too small (minimum {MIN_SIDE}x{MIN_SIDE}).")

    r = inference.classify(img)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    log.info("predict label=%s p_drone=%.3f reasons=%s model=%s latency_ms=%s",
             r["label"], r["p_drone"], r["reasons"], MODEL_VERSION, latency_ms)
    return {
        "label": r["label"],
        "confidence": round(r["confidence"], 4),
        "p_drone": round(r["p_drone"], 4),
        "reasons": r["reasons"],
        "ood_distance": None if r["ood_distance"] is None else round(r["ood_distance"], 1),
        "ood_threshold": None if r["ood_threshold"] is None else round(r["ood_threshold"], 1),
        "model_version": MODEL_VERSION,
        "latency_ms": latency_ms,
    }
