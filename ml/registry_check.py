"""Throwaway check: does the MLflow server accept our registry flow?

Steps: create a model version from a run's "bundle" folder -> put the alias "champion"
on it -> read the alias back -> download the files through the alias.
(The last step is exactly what the app will do when it starts.)

Usage (the three MLFLOW_TRACKING_* settings must be set):
    python ml/registry_check.py <run_id> [model_name]
"""
import os
import sys
import tempfile

import mlflow
from mlflow import MlflowClient

run_id = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "smoke-test-model"
client = MlflowClient()


def step(label, fn):
    try:
        out = fn()
        print(f"OK     {label}: {out}")
        return out
    except Exception as e:  # show the real error, then stop
        print(f"FAILED {label}: {type(e).__name__}: {e}")
        sys.exit(1)


def create_model():
    try:
        client.create_registered_model(name)
        return "created"
    except Exception:
        return "already exists"


def create_version():
    mv = client.create_model_version(name=name, source=f"runs:/{run_id}/bundle", run_id=run_id)
    return mv.version


def download(alias):
    with tempfile.TemporaryDirectory() as d:
        path = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}@{alias}", dst_path=d)
        return sorted(os.listdir(path))


print("MLflow", mlflow.__version__, "->", mlflow.get_tracking_uri())
step("1. registered model", create_model)
version = step("2. model version created from runs:/<run>/bundle", create_version)
step("3. alias champion set", lambda: client.set_registered_model_alias(name, "champion", version) or f"champion -> {version}")
step("4. alias read back", lambda: client.get_model_version_by_alias(name, "champion").version)
step("5. files downloaded through the alias", lambda: download("champion"))
print("ALL OK")
