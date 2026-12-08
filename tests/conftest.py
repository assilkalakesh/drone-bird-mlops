"""Shared test setup: builds a controlled fixture model BEFORE the app modules are imported."""
import atexit
import io
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = ROOT / "app"
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(ROOT / "tests"))

from make_test_model import build  # noqa: E402

# The app reads its settings from environment variables when it is imported,
# so the fixture model must exist and the variables must be set first.
_FIXTURE_DIR = Path(tempfile.mkdtemp(prefix="dronebird-test-"))
atexit.register(shutil.rmtree, _FIXTURE_DIR, ignore_errors=True)
build(_FIXTURE_DIR)
os.environ["MODEL_SOURCE"] = "local"
os.environ["MODEL_PATH"] = str(_FIXTURE_DIR / "model.pt")
os.environ["OOD_PATH"] = str(_FIXTURE_DIR / "ood_stats.pt")
os.environ["MODEL_VERSION"] = "test-1"


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    import api

    # "with" runs the app's startup code, which loads the model
    with TestClient(api.app) as c:
        yield c


@pytest.fixture
def make_image():
    """Factory: make_image(size=(64, 64), mode="RGB", fmt="PNG") -> bytes."""
    from PIL import Image

    def _make(size=(64, 64), mode="RGB", fmt="PNG"):
        color = {"RGB": (120, 130, 140), "RGBA": (120, 130, 140, 255), "L": 128, "P": 5}[mode]
        buf = io.BytesIO()
        Image.new(mode, size, color).save(buf, format=fmt)
        return buf.getvalue()

    return _make