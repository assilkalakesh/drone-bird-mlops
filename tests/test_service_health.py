"""Test group 3: readiness, model information, refresh, and refusing to start without a valid model."""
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

        monkeypatch.setattr(inference, "CURRENT", None)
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
        import inference

        monkeypatch.setitem(inference.CURRENT["meta"], "model_version", "42")
        assert client.get("/model-info").json()["model_version"] == "42"
        assert client.get("/ready").json()["model_version"] == "42"
        r = client.post("/predict", files={"file": ("a.png", make_image(), "image/png")})
        assert r.json()["model_version"] == "42"

    def test_home_page(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert "Drone vs Bird" in r.text


class TestRefresh:
    HEADERS = {"x-refresh-token": "secret"}

    def test_refresh_is_disabled_without_a_token(self, client, monkeypatch):
        monkeypatch.delenv("REFRESH_TOKEN", raising=False)
        assert client.post("/admin/refresh").status_code == 404

    def test_refresh_rejects_a_wrong_token(self, client, monkeypatch):
        monkeypatch.setenv("REFRESH_TOKEN", "secret")
        r = client.post("/admin/refresh", headers={"x-refresh-token": "wrong"})
        assert r.status_code == 401

    def test_refresh_reloads_the_approved_model(self, client, monkeypatch):
        monkeypatch.setenv("REFRESH_TOKEN", "secret")
        r = client.post("/admin/refresh", headers=self.HEADERS)
        assert r.status_code == 200
        assert r.json() == {"previous_version": "test-1", "model_version": "test-1"}

    def test_failed_refresh_keeps_the_previous_model(self, client, monkeypatch, tmp_path):
        monkeypatch.setenv("REFRESH_TOKEN", "secret")
        monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
        r = client.post("/admin/refresh", headers=self.HEADERS)
        assert r.status_code == 502
        assert client.get("/ready").status_code == 200
        assert client.get("/model-info").json()["model_version"] == "test-1"


class TestStartupFailures:
    """Loading the model must fail loudly (so the service is never 'ready') when it is missing or invalid."""

    @staticmethod
    def run_load(drop=(), **overrides):
        env = {k: v for k, v in os.environ.items() if k not in drop}
        env.update(overrides)
        return subprocess.run(
            [sys.executable, "-c", "import inference; inference.load_approved_model()"],
            cwd=APP_DIR, env=env, capture_output=True, text=True, timeout=180, check=False,
        )

    def test_missing_model_file(self, tmp_path):
        result = self.run_load(MODEL_PATH=str(tmp_path / "missing.pt"))
        assert result.returncode != 0
        assert "FileNotFoundError" in result.stderr

    def test_corrupt_model_file(self, tmp_path):
        bad = tmp_path / "corrupt.pt"
        bad.write_bytes(b"not a real checkpoint")
        assert self.run_load(MODEL_PATH=str(bad)).returncode != 0

    def test_registry_mode_needs_a_tracking_uri(self):
        result = self.run_load(drop=("MLFLOW_TRACKING_URI",), MODEL_SOURCE="mlflow")
        assert result.returncode != 0
        assert "MLFLOW_TRACKING_URI" in result.stderr   