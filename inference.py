"""Drone vs Bird inference with an "unknown" option, using ONLY our own trained checkpoints.

Supports both checkpoint types and detects the type automatically:
  - ResNet18 checkpoints from notebook 05 (frozen_backbone = before fine-tuning, or fine-tuned)
  - Net3Conv checkpoints from notebook 04

An image is labelled "unknown" when ANY of these is true:
  1. Feature check : the model's features are far from the bird/drone training features (ood_stats file).
  2. Low confidence: the classifier is not sure between bird and drone.

Settings come from environment variables (MODEL_PATH, OOD_PATH, MIN_CONFIDENCE, OOD_MARGIN).
IMPORTANT: the ood_stats file must be built from the SAME checkpoint you load as the model.
"""
import os

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

WEIGHTS_PATH = os.environ.get("MODEL_PATH", "model.pt")
OOD_PATH = os.environ.get("OOD_PATH", "ood_stats.pt")
DEVICE = "cpu"
CLASSES = ["bird", "drone"]      # label 0 = bird, label 1 = drone (positive logit = drone)
MIN_CONFIDENCE = float(os.environ.get("MIN_CONFIDENCE", 0.85))   # below this -> "unknown"
OOD_MARGIN = float(os.environ.get("OOD_MARGIN", 1.0))            # <1 = stricter, >1 = more permissive


class Net3Conv(nn.Module):
    """Same layers and names as notebook 04 (needed to load those weights)."""

    def __init__(self, cfg):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.conv3 = nn.Conv2d(16, 32, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 12 * 12, 120)
        self.fc2 = nn.Linear(120, 1)
        self.drop = nn.Dropout(cfg["dropout"])
        self.act = {"relu": nn.ReLU, "leaky_relu": lambda: nn.LeakyReLU(0.01),
                    "tanh": nn.Tanh}[cfg["activation"]]()

    def features(self, x):
        x = self.pool(self.act(self.conv1(x)))
        x = self.pool(self.act(self.conv2(x)))
        x = self.pool(self.act(self.conv3(x)))
        return self.act(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.fc2(self.drop(self.features(x))).squeeze(1)


def load_model(path: str = WEIGHTS_PATH):
    try:
        ckpt = torch.load(path, map_location=DEVICE, weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    state = ckpt["model_state_dict"]

    if "layer1.0.conv1.weight" in state:                      # ResNet18 (notebook 05)
        arch = "resnet18"
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
        size = ckpt.get("image_size", 224)
    elif "fc1.weight" in state:                               # Net3Conv (notebook 04)
        arch = "net3conv"
        model = Net3Conv(ckpt["config"])
        size = ckpt.get("image_size", 128)
    else:
        raise ValueError("Unknown checkpoint type")
    model.load_state_dict(state)
    model.to(DEVICE).eval()

    steps = [transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True)]
    if size != 128:   # the dataset images are 128x128; upscale like the training notebook did
        steps.append(transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True))
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(torch.as_tensor(ckpt["normalization_mean"]).flatten().tolist(),
                             torch.as_tensor(ckpt["normalization_std"]).flatten().tolist()),
    ]
    info = {"architecture": arch, "stage": ckpt.get("stage", "from_scratch"),
            "valid_acc": ckpt.get("valid_acc"), "image_size": size}
    return model, transforms.Compose(steps), info


def forward_all(model: nn.Module, x: torch.Tensor):
    """Return (features, logit)."""
    if isinstance(model, Net3Conv):
        feats = model.features(x)
        return feats, model.fc2(feats).squeeze(1)
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    feats = torch.flatten(model.avgpool(x), 1)
    return feats, model.fc(feats).squeeze(1)


MODEL, TRANSFORM, INFO = load_model()
print("Loaded model:", INFO)
OOD = torch.load(OOD_PATH, map_location="cpu", weights_only=True) if os.path.exists(OOD_PATH) else None
if OOD is None:
    print("WARNING: OOD file not found -> the feature check is disabled.")
else:
    with torch.no_grad():
        _dim = forward_all(MODEL, torch.zeros(1, 3, INFO["image_size"], INFO["image_size"]))[0].shape[1]
    if OOD["precision"].shape[0] != _dim:
        print("WARNING: OOD file was built for a different model -> the feature check is disabled.")
        OOD = None


@torch.no_grad()
def classify(img: Image.Image) -> dict:
    x = TRANSFORM(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    feats, logit = forward_all(MODEL, x)
    p_drone = torch.sigmoid(logit).item()
    confidence = max(p_drone, 1.0 - p_drone)

    reasons = []
    distance, threshold = None, None
    if OOD is not None:
        f = feats[0].double().cpu()
        P = OOD["precision"]
        distance = min(float((f - m) @ P @ (f - m)) for m in OOD["means"])
        threshold = OOD["threshold"] * OOD_MARGIN
        if distance > threshold:
            reasons.append("far from bird/drone training images")
    if confidence < MIN_CONFIDENCE:
        reasons.append("low confidence")

    label = "unknown" if reasons else CLASSES[int(p_drone > 0.5)]
    return {
        "label": label, "confidence": confidence, "p_drone": p_drone,
        "ood_distance": distance, "ood_threshold": threshold, "reasons": reasons,
    }