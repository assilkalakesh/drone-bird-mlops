"""Promotion rule: decide if a trained run becomes the new `champion` in the MLflow Model Registry.

    python ml/promote.py <run_id>          compare the run with the current champion, then promote or reject
    python ml/promote.py --rollback <n>    move `champion` back to version n (rollback)

Rule (decided BEFORE looking at results):
  metric            test_balanced_accuracy        (higher is better)
  quality floor     QUALITY_FLOOR [0.96]          below this a model is never accepted
  min improvement   MIN_IMPROVEMENT [0.002]       a candidate must beat the champion by at least this much
  first release     no champion yet -> the run only has to pass the quality floor

Only a PASSING candidate is registered as a model version. A rejected run is not registered; the old champion stays,
and the reason is written on the run (tags promotion_decision / promotion_reason).

Other settings: MODEL_NAME [drone-bird-classifier]   DRY_RUN [0] (1 = only print the decision)
MLflow needs MLFLOW_TRACKING_URI / MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD.
"""
import argparse
import os
import sys
import tempfile

METRIC = "test_balanced_accuracy"
ALIAS = "champion"


def decide(candidate, champion, floor, min_improvement):
    """Return (promote?, reason). `champion` is None when there is no champion yet."""
    if candidate < floor:
        return False, f"rejected: {METRIC} {candidate:.4f} is below the quality floor {floor}"
    if champion is None:
        return True, f"promoted: first champion, {METRIC} {candidate:.4f} passes the floor {floor}"
    gain = candidate - champion
    if gain >= min_improvement - 1e-9:
        return True, (f"promoted: {METRIC} {candidate:.4f} beats the champion {champion:.4f} "
                      f"by {gain:+.4f} (needs at least {min_improvement})")
    return False, (f"rejected: {METRIC} {candidate:.4f} vs champion {champion:.4f} "
                   f"is {gain:+.4f}, less than the required {min_improvement}")


def get_champion(client, name, MlflowException):
    """The model version that carries the `champion` alias, or None if there is no champion yet."""
    exists = None
    try:   # DagsHub answers INVALID_PARAMETER_VALUE (not "does not exist") for a name never registered
        exists = any(m.name == name for m in client.search_registered_models(filter_string=f"name = '{name}'"))
    except MlflowException:
        pass
    if exists is False:
        return None          # this model name has never been registered
    try:
        return client.get_model_version_by_alias(name, ALIAS)
    except MlflowException as e:
        if getattr(e, "error_code", "") == "RESOURCE_DOES_NOT_EXIST":
            return None      # model exists but no champion alias yet
        raise                # any other problem (login, network) must be seen


def verify_download(name, mlflow):
    """Exactly what the app will do at startup: download whatever `champion` points to."""
    with tempfile.TemporaryDirectory() as d:
        path = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}@{ALIAS}", dst_path=d)
        return sorted(os.listdir(path))


def run_scores(client, run_id):
    run = client.get_run(run_id)
    if METRIC not in run.data.metrics:
        raise SystemExit(f"run {run_id} has no metric {METRIC}. Is it a run from ml/train.py?")
    return run.data.metrics[METRIC], run.data.params


def promote(client, name, run_id, floor, min_improvement, dry_run, MlflowException):
    cand_score, cand_params = run_scores(client, run_id)
    champ = get_champion(client, name, MlflowException)
    champ_score = None
    if champ is not None:
        champ_score, champ_params = run_scores(client, champ.run_id)
        # both models must be scored on the same held-out images
        for key in ("heldout_sha256", "n_test"):
            if cand_params.get(key) != champ_params.get(key):
                raise SystemExit(f"cannot compare: {key} differs between the candidate and the champion "
                                 f"(v{champ.version}). They were not scored on the same held-out images.")
    ok, reason = decide(cand_score, champ_score, floor, min_improvement)
    print(f"candidate run {run_id}: {METRIC} = {cand_score:.4f}")
    print("current champion:", "none" if champ is None else f"version {champ.version}, {METRIC} = {champ_score:.4f}")
    print("DECISION", "promoted" if ok else "rejected", "-", reason)

    version = champ.version if champ is not None else None
    if not dry_run:
        if ok:
            try:
                client.create_registered_model(name)
            except MlflowException:
                pass             # already exists
            mv = client.create_model_version(
                name=name, source=f"runs:/{run_id}/bundle", run_id=run_id,
                tags={"data_version": cand_params.get("data_version", "?"),
                      "git_sha": cand_params.get("git_sha", "?"), METRIC: f"{cand_score:.4f}"})
            client.set_registered_model_alias(name, ALIAS, mv.version)
            version = mv.version
        client.set_tag(run_id, "promotion_decision", "promoted" if ok else "rejected")
        client.set_tag(run_id, "promotion_reason", reason)
        client.set_tag(run_id, "promotion_floor", str(floor))
        client.set_tag(run_id, "promotion_min_improvement", str(min_improvement))
        client.set_tag(run_id, "champion_version_after", str(version))
    print("CHAMPION_VERSION", version)
    return ok, version


def rollback(client, name, version, MlflowException):
    client.get_model_version(name, str(version))     # fails clearly if that version does not exist
    before = get_champion(client, name, MlflowException)
    client.set_registered_model_alias(name, ALIAS, str(version))
    print(f"champion: {'none' if before is None else before.version} -> {version}")
    print("CHAMPION_VERSION", version)


def promote_run(run_id):
    """Compare a run with the champion and move the tag if the rule passes. Used by main() and by train.py."""
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException
    client, name = MlflowClient(), os.environ.get("MODEL_NAME", "drone-bird-classifier")
    dry_run = bool(int(os.environ.get("DRY_RUN", 0)))
    print("MLflow", mlflow.__version__, "->", mlflow.get_tracking_uri(), "| model:", name)
    result = promote(client, name, run_id, float(os.environ.get("QUALITY_FLOOR", 0.96)),
                     float(os.environ.get("MIN_IMPROVEMENT", 0.002)), dry_run, MlflowException)
    if not dry_run and result[1] is not None:
        print("files through the champion alias:", verify_download(name, mlflow))
    elif not dry_run:
        print("No champion exists yet; download verification skipped.")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_id", nargs="?")
    p.add_argument("--rollback", metavar="VERSION")
    a = p.parse_args()
    if bool(a.run_id) == bool(a.rollback):
        raise SystemExit("give either a run_id or --rollback VERSION")
    if a.run_id:
        promote_run(a.run_id)
        return
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException
    client, name = MlflowClient(), os.environ.get("MODEL_NAME", "drone-bird-classifier")
    print("MLflow", mlflow.__version__, "->", mlflow.get_tracking_uri(), "| model:", name)
    rollback(client, name, a.rollback, MlflowException)
    print("files through the champion alias:", verify_download(name, mlflow))


if __name__ == "__main__":
    main()
