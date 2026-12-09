"""Test group 1: the /predict endpoint (valid predictions, output format, malformed inputs)."""
import pytest

LABELS = {"bird", "drone", "unknown"}


def post(client, data, name="img.png", content_type="image/png"):
    return client.post("/predict", files={"file": (name, data, content_type)})


class TestPredictionOutput:
    def test_response_format(self, client, make_image):
        r = post(client, make_image())
        assert r.status_code == 200
        body = r.json()
        assert body["label"] in LABELS
        assert 0.0 <= body["p_drone"] <= 1.0
        assert 0.5 <= body["confidence"] <= 1.0
        assert isinstance(body["reasons"], list)
        assert body["latency_ms"] >= 0
        assert body["model_version"] == "test-1"

    def test_probabilities_are_consistent(self, client, make_image):
        body = post(client, make_image()).json()
        assert body["confidence"] == pytest.approx(max(body["p_drone"], 1 - body["p_drone"]), abs=1e-3)

    def test_unknown_always_has_a_reason(self, client, make_image):
        body = post(client, make_image()).json()
        if body["label"] == "unknown":
            assert body["reasons"]
        else:
            assert body["reasons"] == []

    def test_same_image_gives_same_result(self, client, make_image):
        data = make_image()
        assert post(client, data).json()["p_drone"] == post(client, data).json()["p_drone"]

    @pytest.mark.parametrize("mode,fmt", [
        ("RGB", "PNG"), ("RGB", "JPEG"), ("RGBA", "PNG"), ("L", "PNG"), ("L", "JPEG"), ("P", "PNG"),
    ])
    def test_accepts_common_image_modes_and_formats(self, client, make_image, mode, fmt):
        r = post(client, make_image(mode=mode, fmt=fmt))
        assert r.status_code == 200
        assert r.json()["label"] in LABELS

    @pytest.mark.parametrize("size", [(16, 16), (300, 40), (2000, 1500)])
    def test_accepts_unusual_sizes(self, client, make_image, size):
        assert post(client, make_image(size=size)).status_code == 200


class TestMalformedInput:
    def test_empty_file(self, client):
        r = post(client, b"")
        assert r.status_code == 400
        assert "empty" in r.json()["detail"].lower()

    def test_text_file_is_not_an_image(self, client):
        r = post(client, b"this is not an image", name="notes.txt", content_type="text/plain")
        assert r.status_code == 400
        assert "valid image" in r.json()["detail"]

    def test_truncated_image(self, client, make_image):
        r = post(client, make_image(size=(200, 200))[:60])
        assert r.status_code == 400

    @pytest.mark.parametrize("size", [(8, 8), (15, 15), (200, 10)])
    def test_image_too_small(self, client, make_image, size):
        r = post(client, make_image(size=size))
        assert r.status_code == 422
        assert "too small" in r.json()["detail"].lower()

    def test_file_too_large(self, client, monkeypatch):
        import api

        monkeypatch.setattr(api, "MAX_BYTES", 1000)
        assert post(client, b"x" * 2000).status_code == 413

    def test_missing_file_field(self, client):
        assert client.post("/predict").status_code == 422

    def test_wrong_field_name(self, client, make_image):
        r = client.post("/predict", files={"picture": ("a.png", make_image(), "image/png")})
        assert r.status_code == 422

    def test_get_is_not_allowed(self, client):
        assert client.get("/predict").status_code == 405
