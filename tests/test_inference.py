"""Test group 2: checkpoint loading and the "unknown" decision rules."""
import math
import os

import pytest
import torch
from PIL import Image

import inference


def img():
    return Image.new("RGB", (64, 64), (120, 120, 120))


def fake_forward(logit, feat_value=0.0, dim=512):
    """Replace the network with controlled outputs: (features, logit)."""
    def _forward(model, x):
        return torch.full((1, dim), float(feat_value)), torch.tensor([float(logit)])
    return _forward


def fake_ood(threshold):
    return {
        "means": [torch.zeros(512, dtype=torch.float64), torch.ones(512, dtype=torch.float64)],
        "precision": torch.eye(512, dtype=torch.float64),
        "threshold": threshold,
    }


def logit_for(p):
    return math.log(p / (1 - p))


@pytest.fixture(scope="module")
def fixture_model():
    """The tiny test model built by conftest.py, loaded once for this file."""
    return inference.load_model(os.environ["MODEL_PATH"])


@pytest.fixture(autouse=True)
def default_settings(monkeypatch, fixture_model):
    model, transform, info = fixture_model
    monkeypatch.setattr(inference, "CURRENT", {
        "model": model,
        "transform": transform,
        "info": info,
        "ood": fake_ood(1e12),  # huge threshold: the feature check never rejects by accident
        "meta": {"model_version": "unit-test"},
    })
    monkeypatch.setattr(inference, "MIN_CONFIDENCE", 0.85)
    monkeypatch.setattr(inference, "OOD_MARGIN", 1.0)


class TestUnknownRules:
    def test_confident_drone(self, monkeypatch):
        monkeypatch.setattr(inference, "forward_all", fake_forward(6))
        r = inference.classify(img())
        assert r["label"] == "drone" and r["confidence"] > 0.99 and r["reasons"] == []

    def test_confident_bird(self, monkeypatch):
        monkeypatch.setattr(inference, "forward_all", fake_forward(-6))
        assert inference.classify(img())["label"] == "bird"

    def test_even_split_is_unknown(self, monkeypatch):
        monkeypatch.setattr(inference, "forward_all", fake_forward(0))
        r = inference.classify(img())
        assert r["label"] == "unknown" and "low confidence" in r["reasons"]

    @pytest.mark.parametrize("p,expected", [(0.80, "unknown"), (0.88, "unknown"), (0.92, "drone"), (0.999, "drone")])
    def test_confidence_threshold(self, monkeypatch, p, expected):
        monkeypatch.setattr(inference, "MIN_CONFIDENCE", 0.90)
        monkeypatch.setattr(inference, "forward_all", fake_forward(logit_for(p)))
        assert inference.classify(img())["label"] == expected

    def test_far_features_are_unknown_even_if_confident(self, monkeypatch):
        monkeypatch.setitem(inference.CURRENT, "ood", fake_ood(1.0))
        monkeypatch.setattr(inference, "forward_all", fake_forward(6, feat_value=10))
        r = inference.classify(img())
        assert r["label"] == "unknown"
        assert any("far from" in reason for reason in r["reasons"])

    def test_near_features_are_accepted(self, monkeypatch):
        monkeypatch.setitem(inference.CURRENT, "ood", fake_ood(1.0))
        monkeypatch.setattr(inference, "forward_all", fake_forward(6, feat_value=0))
        assert inference.classify(img())["label"] == "drone"

    @pytest.mark.parametrize("margin,expected", [(1.0, "unknown"), (1.5, "drone")])
    def test_ood_margin_scales_the_threshold(self, monkeypatch, margin, expected):
        # all features = 0.5 -> distance to the nearest mean = 512 * 0.25 = 128; threshold = 100 * margin
        monkeypatch.setitem(inference.CURRENT, "ood", fake_ood(100.0))
        monkeypatch.setattr(inference, "OOD_MARGIN", margin)
        monkeypatch.setattr(inference, "forward_all", fake_forward(6, feat_value=0.5))
        assert inference.classify(img())["label"] == expected

    def test_both_reasons_are_reported(self, monkeypatch):
        monkeypatch.setitem(inference.CURRENT, "ood", fake_ood(1.0))
        monkeypatch.setattr(inference, "forward_all", fake_forward(0, feat_value=10))
        assert len(inference.classify(img())["reasons"]) == 2

    def test_prediction_reports_the_loaded_version(self, monkeypatch):
        monkeypatch.setattr(inference, "forward_all", fake_forward(6))
        assert inference.classify(img())["model_version"] == "unit-test"

    def test_classify_refuses_when_no_model_is_loaded(self, monkeypatch):
        monkeypatch.setattr(inference, "CURRENT", None)
        with pytest.raises(RuntimeError, match="not loaded"):
            inference.classify(img())


class TestCheckpointLoading:
    def test_resnet18_checkpoint(self):
        model, transform, info = inference.load_model(os.environ["MODEL_PATH"])
        assert info["architecture"] == "resnet18"
        assert info["stage"] == "frozen_backbone"
        assert info["image_size"] == 224
        assert transform(img()).shape == (3, 224, 224)

    def test_net3conv_checkpoint(self, tmp_path):
        cfg = {"architecture": "3conv", "dropout": 0.3, "activation": "relu"}
        net = inference.Net3Conv(cfg)
        path = tmp_path / "net.pt"
        torch.save({
            "model_state_dict": net.state_dict(), "config": cfg, "image_size": 128,
            "normalization_mean": torch.full((1, 3, 1, 1), 0.5),
            "normalization_std": torch.full((1, 3, 1, 1), 0.25),
        }, path)
        model, transform, info = inference.load_model(str(path))
        assert info["architecture"] == "net3conv" and info["image_size"] == 128
        feats, logit = inference.forward_all(model, transform(img()).unsqueeze(0))
        assert feats.shape == (1, 120) and logit.shape == (1,)

    def test_unknown_checkpoint_type_is_rejected(self, tmp_path):
        path = tmp_path / "bad.pt"
        torch.save({"model_state_dict": {"foo": torch.zeros(1)}}, path)
        with pytest.raises(ValueError, match="Unknown checkpoint"):
            inference.load_model(str(path))

    def test_resnet_features_have_512_dimensions(self):
        model, transform, _ = inference.load_model(os.environ["MODEL_PATH"])
        feats, logit = inference.forward_all(model, transform(img()).unsqueeze(0))
        assert feats.shape == (1, 512) and logit.shape == (1,)


class TestApprovedModelLoading:
    def test_loading_fills_current_with_version_metadata(self, monkeypatch):
        monkeypatch.setattr(inference, "CURRENT", None)
        meta = inference.load_approved_model()
        assert meta["model_version"] == "test-1"
        assert inference.CURRENT["meta"] == meta

    def test_failed_load_keeps_the_previous_model(self, monkeypatch, tmp_path):
        before = inference.CURRENT
        monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pt"))
        with pytest.raises(FileNotFoundError):
            inference.load_approved_model()
        assert inference.CURRENT is before

    def test_ood_file_built_for_another_model_is_rejected(self, monkeypatch, tmp_path):
        before = inference.CURRENT
        wrong = tmp_path / "ood_wrong.pt"
        torch.save({
            "means": torch.zeros(2, 10, dtype=torch.float64),
            "precision": torch.eye(10, dtype=torch.float64),
            "threshold": 1.0,
        }, wrong)
        monkeypatch.setenv("OOD_PATH", str(wrong))
        with pytest.raises(ValueError, match="do not match"):
            inference.load_approved_model()
        assert inference.CURRENT is before