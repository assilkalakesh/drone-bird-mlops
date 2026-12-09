"""Drone vs Bird inference using the approved MLflow champion."""
import os
from pathlib import Path

import mlflow
import torch
from mlflow.tracking import MlflowClient
from PIL import Image
from torch import nn
from torchvision import models, transforms

DEVICE = "cpu"
CLASSES = ["bird", "drone"]

MODEL_NAME = os.environ.get("MODEL_NAME", "drone-bird-classifier")  # must match DagsHub exactly
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "champion")
MODEL_SOURCE_MODE = os.environ.get("MODEL_SOURCE", "mlflow")  # "mlflow" (production) or "local" (tests)

MIN_CONFIDENCE = float(os.environ.get("MIN_CONFIDENCE", "0.85"))
OOD_MARGIN = float(os.environ.get("OOD_MARGIN", "1.0"))


class Net3Conv(nn.Module):
    """Same layers and names as notebook 04."""

    def __init__(self, cfg):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.conv3 = nn.Conv2d(16, 32, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 12 * 12, 120)
        self.fc2 = nn.Linear(120, 1)
        self.drop = nn.Dropout(cfg["dropout"])
        self.act = {
            "relu": nn.ReLU,
            "leaky_relu": lambda: nn.LeakyReLU(0.01),
            "tanh": nn.Tanh,
        }[cfg["activation"]]()

    def features(self, x):
        x = self.pool(self.act(self.conv1(x)))
        x = self.pool(self.act(self.conv2(x)))
        x = self.pool(self.act(self.conv3(x)))
        return self.act(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.fc2(self.drop(self.features(x))).squeeze(1)


def load_model(path: str):
    ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    state = ckpt["model_state_dict"]

    if "layer1.0.conv1.weight" in state:
        arch = "resnet18"
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        size = ckpt.get("image_size", 224)
    elif "fc1.weight" in state:
        arch = "net3conv"
        model = Net3Conv(ckpt["config"])
        size = ckpt.get("image_size", 128)
    else:
        raise ValueError("Unknown checkpoint type")

    model.load_state_dict(state)
    model.to(DEVICE).eval()

    steps = [
        transforms.Resize(
            (128, 128),
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True,
        )
    ]
    if size != 128:
        steps.append(
            transforms.Resize(
                (size, size),
                interpolation=transforms.InterpolationMode.BILINEAR,
                antialias=True,
            )
        )
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(
            torch.as_tensor(ckpt["normalization_mean"]).flatten().tolist(),
            torch.as_tensor(ckpt["normalization_std"]).flatten().tolist(),
        ),
    ]

    info = {
        "architecture": arch,
        "stage": ckpt.get("stage", "from_scratch"),
        "valid_acc": ckpt.get("valid_acc"),
        "image_size": size,
        "data_version": ckpt.get("data_version"),
    }
    return model, transforms.Compose(steps), info


def download_champion():
    """Resolve the champion alias to a version number and download its bundle."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is required.")
    mlflow.set_tracking_uri(tracking_uri)

    registry_uri = os.environ.get("MLFLOW_REGISTRY_URI")
    if registry_uri:
        mlflow.set_registry_uri(registry_uri)

    client = MlflowClient()
    version = client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    print(f"Resolved {MODEL_ALIAS}: {MODEL_NAME} version {version.version}, run {version.run_id}")

    bundle_dir = client.download_artifacts(run_id=version.run_id, path="bundle")
    bundle_path = Path(bundle_dir)
    model_path = bundle_path / "model.pt"
    ood_path = bundle_path / "ood_stats.pt"

    for p in (model_path, ood_path):
        if not p.is_file():
            raise FileNotFoundError(f"Champion bundle is missing: {p}")

    metadata = {
        "model_version": str(version.version),
        "model_name": version.name,
        "run_id": version.run_id,
        "source": f"models:/{MODEL_NAME}@{MODEL_ALIAS}",
        "alias": MODEL_ALIAS,
    }
    return model_path, ood_path, metadata


def load_local_model():
    """Explicit local mode (tests, CI smoke test). Not the production default."""
    model_path = Path(os.environ.get("MODEL_PATH", "model.pt"))
    ood_path = Path(os.environ.get("OOD_PATH", "ood_stats.pt"))

    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not ood_path.is_file():
        raise FileNotFoundError(f"OOD file not found: {ood_path}")

    metadata = {
        "model_version": os.environ.get("MODEL_VERSION", "local-dev"),
        "model_name": "local",
        "run_id": None,
        "source": str(model_path),
        "alias": None,
    }
    return model_path, ood_path, metadata


def forward_all(model: nn.Module, x: torch.Tensor):
    """Return features and logit."""
    if isinstance(model, Net3Conv):
        feats = model.features(x)
        return feats, model.fc2(feats).squeeze(1)

    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    feats = torch.flatten(model.avgpool(x), 1)
    return feats, model.fc(feats).squeeze(1)


CURRENT = None  # becomes a dict: model, transform, info, ood, meta


def load_approved_model():
    """Download + load the approved model. Replaces CURRENT only if everything succeeds."""
    global CURRENT

    if MODEL_SOURCE_MODE == "mlflow":
        model_path, ood_path, meta = download_champion()
    elif MODEL_SOURCE_MODE == "local":
        model_path, ood_path, meta = load_local_model()
    else:
        raise ValueError("MODEL_SOURCE must be 'mlflow' or 'local'.")

    model, transform, info = load_model(str(model_path))
    ood = torch.load(ood_path, map_location="cpu", weights_only=True)

    size = info["image_size"]
    with torch.no_grad():
        dim = forward_all(model, torch.zeros(1, 3, size, size))[0].shape[1]
    if ood["precision"].shape[0] != dim:
        raise ValueError("OOD statistics do not match the loaded model.")

    # Only now, after every check passed, we swap the new model in.
    CURRENT = {"model": model, "transform": transform, "info": info, "ood": ood, "meta": meta}
    print("Loaded model:", meta)
    return meta


@torch.no_grad()
def classify(img: Image.Image) -> dict:
    cur = CURRENT  # snapshot: a refresh during this request cannot mix two models
    if cur is None:
        raise RuntimeError("Model not loaded")

    x = cur["transform"](img.convert("RGB")).unsqueeze(0).to(DEVICE)
    feats, logit = forward_all(cur["model"], x)

    p_drone = torch.sigmoid(logit).item()
    confidence = max(p_drone, 1.0 - p_drone)

    ood = cur["ood"]
    f = feats[0].double().cpu()
    distance = min(float((f - m) @ ood["precision"] @ (f - m)) for m in ood["means"])
    threshold = ood["threshold"] * OOD_MARGIN

    reasons = []
    if distance > threshold:
        reasons.append("far from bird/drone training images")
    if confidence < MIN_CONFIDENCE:
        reasons.append("low confidence")

    label = "unknown" if reasons else CLASSES[int(p_drone > 0.5)]
    return {
        "label": label,
        "confidence": confidence,
        "p_drone": p_drone,
        "ood_distance": distance,
        "ood_threshold": threshold,
        "reasons": reasons,
        "model_version": cur["meta"]["model_version"],
    }