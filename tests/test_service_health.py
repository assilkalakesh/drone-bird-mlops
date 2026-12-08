"""Test group 3: readiness, model information, and refusing to start without a valid model."""
import os
import subprocess
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent / "app"


class TestHealthAndReadiness:
    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200 and r.json() == {"status": "ok"}

    def test_ready_when_model_is_loaded(self, client):
        r = client.get("/ready")
        assert r.status_code == 200
        assert r.json()["status"] == "ready" and r.json()["model_version"] == "test-1"

    def test_not_ready_without_a_model(self, client, monkeypatch):
        import inference

        monkeypatch.setattr(inference, "MODEL", None)
        r = client.get("/ready")
        assert r.status_code == 503
        assert "not loaded" in r.json()["detail"]


class TestModelInfo:
    def test_model_info_fields(self, client):
        body = client.get("/model-info").json()
        assert body["model_version"] == "test-1"
        assert body["architecture"] == "resnet18"
        assert body["stage"] == "frozen_backbone"
        assert body["image_size"] == 224
        assert body["feature_check"] is True
        assert 0 < body["min_confidence"] <= 1

    def test_loaded_version_is_visible_everywhere(self, client, make_image, monkeypatch):
        import api

        monkeypatch.setattr(api, "MODEL_VERSION", "42")
        assert client.get("/model-info").json()["model_version"] == "42"
        assert client.get("/ready").json()["model_version"] == "42"
        r = client.post("/predict", files={"file": ("a.png", make_image(), "image/png")})
        assert r.json()["model_version"] == "42"

    def test_home_page(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert "Drone vs Bird" in r.text


class TestStartupFailures:
    """The service must not start (so it is never 'ready') with a missing or corrupt model."""

    @staticmethod
    def run_import(model_path):
        env = {**os.environ, "MODEL_PATH": str(model_path)}
        return subprocess.run([sys.executable, "-c", "import inference"], cwd=APP_DIR, env=env,
                              capture_output=True, text=True, timeout=180, check=False)

    def test_missing_model_file(self, tmp_path):
        result = self.run_import(tmp_path / "missing.pt")
        assert result.returncode != 0
        assert "FileNotFoundError" in result.stderr

    def test_corrupt_model_file(self, tmp_path):
        bad = tmp_path / "corrupt.pt"
        bad.write_bytes(b"not a real checkpoint")
        assert self.run_import(bad).returncode != 0
