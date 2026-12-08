"""Create a tiny TEST model bundle (random weights, same file format as ml/train.py).

Used by the unit tests (conftest.py) and by the Docker smoke test in CI.
Usage:  python tests/make_test_model.py <output_dir>
Creates: model.pt, ood_stats.pt, sample.png
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build(out_dir) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    model = models.resnet18(weights=None)            # no download, random weights
    model.fc = nn.Linear(model.fc.in_features, 1)
    torch.save({
        "model_state_dict": model.state_dict(),
        "image_size": 224,
        "normalization_mean": MEAN,
        "normalization_std": STD,
        "stage": "frozen_backbone",
        "valid_acc": 0.5,
    }, out / "model.pt")

    # Very large threshold: the feature check never rejects by accident in basic tests.
    torch.save({
        "means": torch.zeros(2, 512, dtype=torch.float64),
        "precision": torch.eye(512, dtype=torch.float64),
        "threshold": 1e12,
    }, out / "ood_stats.pt")

    Image.new("RGB", (128, 128), (90, 140, 200)).save(out / "sample.png")
    return out


if __name__ == "__main__":
    print("created", build(sys.argv[1] if len(sys.argv) > 1 else "ci-model"))
