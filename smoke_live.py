"""Smoke test against a running deployment (used by deploy.yml, and reusable after a
promotion or a rollback).

Environment:
  APP_URL                 base URL of the service, e.g. https://xxxx.execute-api.eu-north-1.amazonaws.com
  EXPECTED_VERSION        optional. If not set, the version behind the champion alias is read
                          from the MLflow registry (needs MLFLOW_TRACKING_URI, _USERNAME, _PASSWORD)
  MODEL_NAME / MODEL_ALIAS  default drone-bird-classifier / champion
  READY_TIMEOUT           seconds to wait for /ready (default 600)
"""
import io
import os
import sys
import time

import requests
from PIL import Image

APP_URL = os.environ["APP_URL"].rstrip("/")
READY_TIMEOUT = int(os.environ.get("READY_TIMEOUT", "600"))
LABELS = {"bird", "drone", "unknown"}


def fail(message):
    print(f"SMOKE TEST FAILED: {message}")
    sys.exit(1)


def wait_ready():
    deadline = time.time() + READY_TIMEOUT
    while time.time() < deadline:
        try:
            r = requests.get(f"{APP_URL}/ready", timeout=15)
            if r.status_code == 200:
                print("ready:", r.json())
                return
            print("not ready yet, HTTP", r.status_code)
        except requests.RequestException as exc:
            print("waiting for the service:", exc)
        time.sleep(10)
    fail(f"/ready did not return 200 within {READY_TIMEOUT} seconds")


def expected_version():
    version = os.environ.get("EXPECTED_VERSION")
    if version:
        return str(version)
    from mlflow.tracking import MlflowClient

    name = os.environ.get("MODEL_NAME", "drone-bird-classifier")
    alias = os.environ.get("MODEL_ALIAS", "champion")
    return str(MlflowClient().get_model_version_by_alias(name, alias).version)


def png_bytes():
    img = Image.effect_noise((224, 224), 64).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main():
    wait_ready()
    want = expected_version()

    info = requests.get(f"{APP_URL}/model-info", timeout=30)
    if info.status_code != 200:
        fail(f"/model-info returned HTTP {info.status_code}")
    got = str(info.json().get("model_version"))
    print(f"model version: expected {want}, loaded {got}")
    if got != want:
        fail(f"loaded version {got} is not the champion version {want}")

    r = requests.post(
        f"{APP_URL}/predict",
        files={"file": ("sample.png", png_bytes(), "image/png")},
        timeout=60,
    )
    if r.status_code != 200:
        fail(f"/predict returned HTTP {r.status_code}: {r.text[:200]}")
    body = r.json()
    print("prediction:", body)
    if body.get("label") not in LABELS:
        fail(f"unexpected label {body.get('label')!r}")
    if str(body.get("model_version")) != want:
        fail("the prediction reports a different model version")

    bad = requests.post(
        f"{APP_URL}/predict",
        files={"file": ("bad.txt", b"this is not an image", "text/plain")},
        timeout=30,
    )
    if bad.status_code != 400:
        fail(f"a bad upload should return HTTP 400, got {bad.status_code}")

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
