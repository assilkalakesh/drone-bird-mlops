"""FastAPI service for the Drone vs Bird classifier.

Run locally:   uvicorn api:app --port 8000      then open http://127.0.0.1:8000
Endpoints:     GET  /              web page (upload an image)
               POST /predict       multipart file -> JSON prediction
               GET  /health        liveness (the process is up)
               GET  /ready         readiness (200 only when the approved model is loaded)
               GET  /model-info    which model version is loaded
               POST /admin/refresh re-resolve the champion alias and reload (needs REFRESH_TOKEN)
"""
import io
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image

import inference

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("dronebird")

MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "5")) * 1024 * 1024
MIN_SIDE = 16
Image.MAX_IMAGE_PIXELS = 50_000_000  # protects against decompression bombs
REFRESH_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(_app):
    try:
        inference.load_approved_model()
    except Exception:  # noqa: BLE001 - any failure must leave the service alive but NOT ready
        log.exception("Could not load the approved model; the service stays NOT ready")
    yield


app = FastAPI(title="Drone vs Bird Classifier", lifespan=lifespan)
INDEX = Path(__file__).parent / "static" / "index.html"


def current():
    cur = inference.CURRENT
    if cur is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return cur


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(INDEX)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    cur = current()
    return {"status": "ready", "model_version": cur["meta"]["model_version"]}


@app.get("/model-info")
def model_info():
    cur = current()
    return {
        **cur["meta"],
        **cur["info"],
        "feature_check": True,
        "min_confidence": inference.MIN_CONFIDENCE,
        "ood_margin": inference.OOD_MARGIN,
    }


@app.post("/admin/refresh")
def refresh(request: Request):
    expected = os.environ.get("REFRESH_TOKEN")
    if not expected:
        raise HTTPException(status_code=404, detail="refresh is disabled")
    given = request.headers.get("x-refresh-token", "")
    if not secrets.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="invalid token")

    with REFRESH_LOCK:
        before = inference.CURRENT["meta"]["model_version"] if inference.CURRENT else None
        try:
            meta = inference.load_approved_model()
        except Exception as exc:  # noqa: BLE001
            log.exception("refresh failed; keeping the previous model")
            raise HTTPException(status_code=502,
                                detail="refresh failed, previous model kept (see logs)") from exc
    log.info("refresh: %s -> %s", before, meta["model_version"])
    return {"previous_version": before, "model_version": meta["model_version"]}


@app.post("/predict")
def predict(file: UploadFile = File(...)):  # noqa: B008
    current()  # 503 if the model is not loaded
    start = time.perf_counter()
    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large (max {MAX_BYTES // 1024 // 1024} MB).")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail="The file is not a valid image.") from exc
    if min(img.size) < MIN_SIDE:
        raise HTTPException(status_code=422, detail=f"Image too small (minimum {MIN_SIDE}x{MIN_SIDE}).")

    r = inference.classify(img)
    latency_ms = round((time.perf_counter() - start) * 1000, 1)
    log.info("predict label=%s p_drone=%.3f reasons=%s model=%s latency_ms=%s",
             r["label"], r["p_drone"], r["reasons"], r["model_version"], latency_ms)
    return {
        "label": r["label"],
        "confidence": round(r["confidence"], 4),
        "p_drone": round(r["p_drone"], 4),
        "reasons": r["reasons"],
        "ood_distance": round(r["ood_distance"], 1),
        "ood_threshold": round(r["ood_threshold"], 1),
        "model_version": r["model_version"],
        "latency_ms": latency_ms,
    }