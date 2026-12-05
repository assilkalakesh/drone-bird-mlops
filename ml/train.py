"""Train the Drone-vs-Bird classifier (ResNet18, frozen backbone) and log it to MLflow.

What it does
  1. Loads data/dataset_<DATA_VERSION>.npz (keys: images, labels, split, source).
  2. Runs every image once through the frozen ResNet18 to get 512 features.
     (The backbone never changes, so this equals notebook 05's frozen stage, but much faster.)
  3. Trains only the last layer (512 -> 1) with Adam + BCEWithLogitsLoss.
     The epoch with the lowest VALIDATION loss is kept.
  4. Evaluates once on the TEST split. Primary metric: test_balanced_accuracy (higher is better).
  5. Builds the "unknown" helper (ood_stats.pt) from the same model's training features.
  6. Logs params, metrics, git commit, DVC hash and the model bundle to MLflow.

Settings come from environment variables (defaults in brackets):
  DATA_VERSION [v1]   DATA_DIR [data]   SEED [0]   LR [0.001]   EPOCHS [5]   BATCH_SIZE [32]
  OUT_DIR [artifacts]   MLFLOW_EXPERIMENT [drone-bird]   RUN_NAME []
  REGISTER [0]  (1 = register the model in the MLflow Model Registry)   MODEL_NAME [drone-bird-classifier]
  OOD_PERCENTILE [99]   PRETRAINED [1] (0 = random weights, only for fast tests)   LIMIT [0] (>0 = use only N images per split, tests only)
MLflow itself uses MLFLOW_TRACKING_URI / MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD.
The script stops if MLFLOW_TRACKING_URI is missing (otherwise the run would stay in a local 'mlruns' folder).
  ALLOW_LOCAL [0]  (1 = allow a local-only run on purpose)

Run from the repo root:   python ml/train.py
"""
import copy
import hashlib
import json
import os
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]   # ImageNet values, the same ones notebook 05 used
STD = [0.229, 0.224, 0.225]


def env(name, default, cast=str):
    return cast(os.environ.get(name, default))


# ---------- small helpers (numpy only) ----------

def sha256_of(*arrays):
    """Same fingerprint as ml/make_versions.py, so the hashes can be compared."""
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def git_sha():
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def dvc_md5(dvc_file):
    for line in Path(dvc_file).read_text().splitlines():
        line = line.strip().lstrip("- ")
        if line.startswith("md5:"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def compute_metrics(y, logits, source=None):
    """y: 0 = bird, 1 = drone. A positive logit means drone."""
    y = np.asarray(y).astype(int)
    z = np.asarray(logits, dtype=np.float64)
    p = np.clip(sigmoid(z), 1e-7, 1 - 1e-7)
    pred = (z > 0).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    rec_drone = tp / max(tp + fn, 1)
    rec_bird = tn / max(tn + fp, 1)
    f1 = []
    for t, f_p, f_n in ((tp, fp, fn), (tn, fn, fp)):
        prec = t / max(t + f_p, 1); rec = t / max(t + f_n, 1)
        f1.append(2 * prec * rec / max(prec + rec, 1e-12))
    out = {
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": (rec_drone + rec_bird) / 2,
        "f1_macro": float(np.mean(f1)),
        "bce": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if source is not None:
        for s in sorted(set(source)):
            m = np.asarray(source) == s
            out[f"accuracy_source_{s}"] = float((pred[m] == y[m]).mean())
    return out


def fit_ood(train_feats, train_y, valid_feats, percentile):
    """Class means + shared precision matrix from TRAIN features; threshold from VALID features.

    distance(f) = min over classes of (f - mean)^T P (f - mean)   (same formula as inference.py)
    """
    f = np.asarray(train_feats, dtype=np.float64)
    y = np.asarray(train_y).astype(int)
    means = np.stack([f[y == c].mean(axis=0) for c in (0, 1)])
    centered = f - means[y]
    cov = centered.T @ centered / (len(f) - 1)
    cov += np.eye(cov.shape[0]) * (1e-5 * np.trace(cov) / cov.shape[0])   # keeps it invertible
    precision = np.linalg.inv(cov)

    def min_dist(x):
        d = [np.einsum("ij,jk,ik->i", x - m, precision, x - m) for m in means]
        return np.min(d, axis=0)

    threshold = float(np.percentile(min_dist(np.asarray(valid_feats, dtype=np.float64)), percentile))
    return means, precision, threshold


# ---------- torch parts ----------

def make_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE),
                          interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


@torch.no_grad()
def extract_features(backbone, images, tfm, batch_size):
    backbone.eval()   # BatchNorm statistics stay fixed, like notebook 05
    out = []
    for i in range(0, len(images), batch_size):
        batch = torch.stack([tfm(Image.fromarray(a)) for a in images[i:i + batch_size]])
        out.append(backbone(batch).numpy())
        if (i // batch_size) % 50 == 0:
            print(f"  features {i}/{len(images)}", flush=True)   # progress, so it does not look frozen
    return np.concatenate(out)


def head_logits(head, feats):
    with torch.no_grad():
        return head(torch.as_tensor(feats, dtype=torch.float32)).squeeze(1).numpy()


def train_head(f_tr, y_tr, f_va, y_va, lr, epochs, batch_size, seed):
    torch.manual_seed(seed)
    head = nn.Linear(f_tr.shape[1], 1)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)
    x = torch.as_tensor(f_tr, dtype=torch.float32)
    y = torch.as_tensor(y_tr, dtype=torch.float32)
    best, history = None, []
    for epoch in range(1, epochs + 1):
        total = 0.0
        for idx in torch.randperm(len(x), generator=gen).split(batch_size):
            opt.zero_grad()
            loss = loss_fn(head(x[idx]).squeeze(1), y[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        va = compute_metrics(y_va, head_logits(head, f_va))
        row = {"epoch": epoch, "train_loss": total / len(x),
               "valid_loss": va["bce"], "valid_accuracy": va["accuracy"]}
        history.append(row)
        print(f"epoch {epoch}/{epochs} train_loss={row['train_loss']:.4f} "
              f"valid_loss={row['valid_loss']:.4f} valid_acc={row['valid_accuracy']:.4f}")
        if best is None or row["valid_loss"] < best["valid_loss"]:   # keep lowest validation BCE
            best = {**row, "state": copy.deepcopy(head.state_dict())}
    head.load_state_dict(best["state"])
    return head, best, history


def main():
    if not os.environ.get("MLFLOW_TRACKING_URI") and not env("ALLOW_LOCAL", 0, int):
        raise SystemExit(
            "MLFLOW_TRACKING_URI is not set, so this run would only be saved in a local 'mlruns' folder "
            "and never reach the shared MLflow server.\n"
            "Set MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD, "
            "or set ALLOW_LOCAL=1 to run locally on purpose.")
    version = env("DATA_VERSION", "v1")
    data_dir = Path(env("DATA_DIR", "data"))
    seed, lr = env("SEED", 0, int), env("LR", 0.001, float)
    epochs, bs = env("EPOCHS", 5, int), env("BATCH_SIZE", 32, int)
    limit, percentile = env("LIMIT", 0, int), env("OOD_PERCENTILE", 99, float)
    out_dir = Path(env("OUT_DIR", "artifacts")) / "bundle"
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # --- data ---
    data_file = data_dir / f"dataset_{version}.npz"
    with np.load(data_file, allow_pickle=False) as d:
        images, labels = d["images"], d["labels"]
        split, source = d["split"].astype(str), d["source"].astype(str)
    held_out = split != "train"
    heldout_sha = sha256_of(images[held_out], labels[held_out])   # same value in v1 and v2
    idx = {}
    for s in ("train", "valid", "test"):
        ix = np.flatnonzero(split == s)
        if limit and limit < len(ix):
            ix = np.sort(np.random.default_rng(seed).choice(ix, limit, replace=False))
        idx[s] = ix
    y = {s: labels[idx[s]].astype(np.float32) for s in idx}
    print({s: len(idx[s]) for s in idx}, "from", data_file)

    # --- model: frozen ResNet18 backbone ---
    weights = models.ResNet18_Weights.DEFAULT if env("PRETRAINED", 1, int) else None
    model = models.resnet18(weights=weights)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Identity()   # the backbone now returns the 512 features
    tfm = make_transform()
    feats = {s: extract_features(model, images[idx[s]], tfm, bs) for s in idx}

    import mlflow
    mlflow.set_experiment(env("MLFLOW_EXPERIMENT", "drone-bird"))
    with mlflow.start_run(run_name=env("RUN_NAME", f"{version}-frozen-lr{lr}-seed{seed}") or None) as run:
        sha, md5 = git_sha(), dvc_md5(f"{data_file}.dvc")
        params = {"data_version": version, "dvc_md5": md5, "git_sha": sha, "heldout_sha256": heldout_sha,
                  "stage": "frozen_backbone", "architecture": "resnet18", "learning_rate": lr,
                  "epochs": epochs, "batch_size": bs, "seed": seed, "image_size": IMAGE_SIZE,
                  "pretrained": weights is not None, "ood_percentile": percentile,
                  "n_train": len(idx["train"]), "n_valid": len(idx["valid"]), "n_test": len(idx["test"])}
        mlflow.log_params(params)
        mlflow.set_tags({"git_sha": sha, "dvc_md5": md5, "data_version": version})

        # --- train the head, then evaluate ---
        head, best, history = train_head(feats["train"], y["train"], feats["valid"], y["valid"],
                                         lr, epochs, bs, seed)
        for row in history:
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=row["epoch"])
        valid_m = compute_metrics(y["valid"], head_logits(head, feats["valid"]))
        test_m = compute_metrics(y["test"], head_logits(head, feats["test"]), source[idx["test"]])
        summary = {"best_epoch": best["epoch"],
                   "valid_accuracy": valid_m["accuracy"], "valid_bce": valid_m["bce"],
                   "test_balanced_accuracy": test_m["balanced_accuracy"],   # PRIMARY metric
                   "test_accuracy": test_m["accuracy"], "test_f1_macro": test_m["f1_macro"],
                   "test_bce": test_m["bce"]}
        summary.update({f"test_{k}": v for k, v in test_m.items() if k.startswith("accuracy_source_")})
        mlflow.log_metrics(summary)

        # --- "unknown" helper, built from the SAME model ---
        means, precision, threshold = fit_ood(feats["train"], y["train"], feats["valid"], percentile)

        # --- save the bundle: model.pt + ood_stats.pt (formats that inference.py already reads) ---
        model.fc = head
        torch.save({"model_state_dict": model.state_dict(), "image_size": IMAGE_SIZE,
                    "normalization_mean": MEAN, "normalization_std": STD,
                    "stage": "frozen_backbone", "valid_acc": valid_m["accuracy"],
                    "seed": seed, "epoch": best["epoch"], "learning_rate": lr, "data_version": version},
                   out_dir / "model.pt")
        torch.save({"means": torch.as_tensor(means), "precision": torch.as_tensor(precision),
                    "threshold": threshold}, out_dir / "ood_stats.pt")
        report = {"params": params, "summary": summary, "valid": valid_m, "test": test_m, "history": history}
        (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
        mlflow.log_artifacts(str(out_dir), artifact_path="bundle_files")
        model_info = mlflow.pytorch.log_model(
    		model,
    		name="bundle",
    		serialization_format="pickle"
	)
        mlflow.log_dict(report, "evaluation/metrics.json")

        if env("REGISTER", 0, int):
            mv = mlflow.register_model(model_info.model_uri, env("MODEL_NAME", "drone-bird-classifier"))
            mlflow.set_tag("registered_model_version", str(mv.version))
            print("registered model version:", mv.version)

        print("RUN_ID", run.info.run_id)
        print(f"PRIMARY_METRIC test_balanced_accuracy={summary['test_balanced_accuracy']:.4f}")


if __name__ == "__main__":
    main()
