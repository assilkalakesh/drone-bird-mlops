
"""Promotion rule and rollback audit logging for the MLflow Model Registry.

    python ml/promote.py <run_id>
    python ml/promote.py --rollback <version> --reason "Reason for rollback"
"""
import argparse
import os
import tempfile
from datetime import datetime, timezone

METRIC = "test_balanced_accuracy"
ALIAS = "champion"


def decide(candidate, champion, floor, min_improvement):
    """Return (promote?, reason)."""
    if candidate < floor:
        return False, f"rejected: {METRIC} {candidate:.4f} is below the quality floor {floor}"
    if champion is None:
        return True, f"promoted: first champion, {METRIC} {candidate:.4f} passes the floor {floor}"
    gain = candidate - champion
    if gain >= min_improvement - 1e-9:
        return True, (
            f"promoted: {METRIC} {candidate:.4f} beats the champion "
            f"{champion:.4f} by {gain:+.4f} (needs at least {min_improvement})"
        )
    return False, (
        f"rejected: {METRIC} {candidate:.4f} vs champion {champion:.4f} "
        f"is {gain:+.4f}, less than the required {min_improvement}"
    )


def get_champion(client, name, MlflowException):
    """Return the model version carrying the champion alias, or None."""
    exists = None
    try:
        exists = any(
            m.name == name
            for m in client.search_registered_models(filter_string=f"name = '{name}'")
        )
    except MlflowException:
        pass

    if exists is False:
        return None

    try:
        return client.get_model_version_by_alias(name, ALIAS)
    except MlflowException as e:
        if getattr(e, "error_code", "") == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise


def verify_download(name, mlflow):
    """Verify that the champion model can be downloaded."""
    with tempfile.TemporaryDirectory() as d:
        path = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{name}@{ALIAS}", dst_path=d
        )
        return sorted(os.listdir(path))


def run_scores(client, run_id):
    run = client.get_run(run_id)
    if METRIC not in run.data.metrics:
        raise SystemExit(
            f"run {run_id} has no metric {METRIC}. Is it a run from ml/train.py?"
        )
    return run.data.metrics[METRIC], run.data.params


def promote(client, name, run_id, floor, min_improvement, dry_run, MlflowException):
    cand_score, cand_params = run_scores(client, run_id)
    champ = get_champion(client, name, MlflowException)
    champ_score = None

    if champ is not None:
        champ_score, champ_params = run_scores(client, champ.run_id)
        for key in ("heldout_sha256", "n_test"):
            if cand_params.get(key) != champ_params.get(key):
                raise SystemExit(
                    f"cannot compare: {key} differs between the candidate "
                    f"and the champion (v{champ.version}). They were not "
                    "scored on the same held-out images."
                )

    ok, reason = decide(cand_score, champ_score, floor, min_improvement)

    print(f"candidate run {run_id}: {METRIC} = {cand_score:.4f}")
    print(
        "current champion:",
        "none" if champ is None else
        f"version {champ.version}, {METRIC} = {champ_score:.4f}"
    )
    print("DECISION", "promoted" if ok else "rejected", "-", reason)

    version = champ.version if champ is not None else None

    if not dry_run:
        if ok:
            try:
                client.create_registered_model(name)
            except MlflowException:
                pass

            mv = client.create_model_version(
                name=name,
                source=f"runs:/{run_id}/bundle",
                run_id=run_id,
                tags={
                    "data_version": cand_params.get("data_version", "?"),
                    "git_sha": cand_params.get("git_sha", "?"),
                    METRIC: f"{cand_score:.4f}",
                },
            )
            client.set_registered_model_alias(name, ALIAS, mv.version)
            version = mv.version

        client.set_tag(run_id, "promotion_decision", "promoted" if ok else "rejected")
        client.set_tag(run_id, "promotion_reason", reason)
        client.set_tag(run_id, "promotion_floor", str(floor))
        client.set_tag(run_id, "promotion_min_improvement", str(min_improvement))
        client.set_tag(run_id, "champion_version_after", str(version))

    print("CHAMPION_VERSION", version)
    return ok, version


def rollback(client, name, version, MlflowException, reason):
    """Move champion to an existing version and record a permanent audit run."""
    target = client.get_model_version(name, str(version))
    before = get_champion(client, name, MlflowException)

    previous_version = str(before.version) if before is not None else "none"

    # Move the champion alias.
    client.set_registered_model_alias(name, ALIAS, str(version))

    print(f"champion: {previous_version} -> {version}")
    print("CHAMPION_VERSION", version)

    # Record this rollback as a separate MLflow run.
    timestamp = datetime.now(timezone.utc).isoformat()

    tags = {
        "event_type": "rollback",
        "model_name": name,
        "rollback_from_version": previous_version,
        "rollback_to_version": str(version),
        "rollback_reason": reason,
        "rollback_timestamp_utc": timestamp,
        "rollback_status": "success",
    }

    try:
        audit_run = client.create_run(
            experiment_id="0",
            tags=tags,
        )
        client.set_terminated(audit_run.info.run_id)

        print("ROLLBACK_AUDIT_RUN", audit_run.info.run_id)
        print("ROLLBACK_HISTORY", "recorded in MLflow")
    except Exception as e:
        print("WARNING: rollback succeeded, but audit logging failed:", str(e))
        print("The champion alias was already changed.")

    return target


def promote_run(run_id):
    """Compare a run with the champion and promote or reject it."""
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    name = os.environ.get("MODEL_NAME", "drone-bird-classifier")
    dry_run = bool(int(os.environ.get("DRY_RUN", 0)))

    print("MLflow", mlflow.__version__, "->", mlflow.get_tracking_uri(), "| model:", name)

    result = promote(
        client,
        name,
        run_id,
        float(os.environ.get("QUALITY_FLOOR", 0.96)),
        float(os.environ.get("MIN_IMPROVEMENT", 0.002)),
        dry_run,
        MlflowException,
    )

    if not dry_run and result[1] is not None:
        print("files through the champion alias:", verify_download(name, mlflow))
    elif not dry_run:
        print("No champion exists yet; download verification skipped.")

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id", nargs="?")
    parser.add_argument("--rollback", metavar="VERSION")
    parser.add_argument(
        "--reason",
        default="Manual rollback",
        help="Reason for rolling back the champion",
    )

    args = parser.parse_args()

    if bool(args.run_id) == bool(args.rollback):
        raise SystemExit("give either a run_id or --rollback VERSION")

    if args.run_id:
        promote_run(args.run_id)
        return

    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    name = os.environ.get("MODEL_NAME", "drone-bird-classifier")

    print("MLflow", mlflow.__version__, "->", mlflow.get_tracking_uri(), "| model:", name)

    rollback(
        client,
        name,
        args.rollback,
        MlflowException,
        args.reason,
    )

    print("files through the champion alias:", verify_download(name, mlflow))


if __name__ == "__main__":
    main()
