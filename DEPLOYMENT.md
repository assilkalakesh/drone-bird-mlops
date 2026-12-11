# Deployment guide

Drone vs Bird classifier: a FastAPI service in a Docker image, serving the approved MLflow model.


## 1. Architecture

```
Browser or client
      |  HTTPS
API Gateway (HTTP API "secure-web", id neueljb0y8, stage $default, eu-north-1)
      |  HTTP
Application Load Balancer "drone-bird-alb"
      |
ECS service "drone-bird-service" in cluster "dronw-birs-cluster"   <--   launch type: EC2 or Fargate
  task: Docker image drone-bird-app:<commit SHA> from Amazon ECR (FastAPI + PyTorch, CPU only)
      |  at startup, and on POST /admin/refresh
MLflow Model Registry on DagsHub  --> model "drone-bird-classifier", alias "champion"

Training data: DVC pointers in Git, data in Azure Blob Storage (remote "myazure").
```

- **Production URL:** https://neueljb0y8.execute-api.eu-north-1.amazonaws.com (readiness: `/ready`, loaded model: `/model-info`).
- The load balancer URL itself only speaks HTTP. API Gateway adds the HTTPS endpoint, because CloudFront could not be used on this AWS account (account verification pending).
- The container loads the model that the alias `champion` points to, and reports that version in `/model-info` and in every prediction. It reports ready (`/ready` = 200) only after the model is loaded; otherwise `/ready` answers 503.

### AWS resources (region eu-north-1)

| Resource | Name |
|---|---|
| Amazon ECR repository (private, tags immutable) | `drone-bird-app` |
| ECS cluster | `dronw-birs-cluster` |
| ECS service | `drone-bird-service` |
| Application Load Balancer | `drone-bird-alb` |
| API Gateway HTTP API | `secure-web` (id `neueljb0y8`), routes `ANY /{proxy+}` and `ANY /` to the load balancer |

  the exact spelling of the cluster and API names in the AWS console. Check with
`aws ecs list-clusters --region eu-north-1` and `aws apigatewayv2 get-apis --region eu-north-1`.

## 2. Branches and workflows

Flow: `feature/*` -> `dev` -> `staging` -> `main`, always through pull requests. A repository ruleset protects `dev`, `staging` and `main`: a pull request, one approval and the checks `test` and `docker-smoke` are required, direct pushes and force pushes are blocked, and nobody can bypass it.

| Trigger | Workflow file | Jobs | What it does |
|---|---|---|---|
| Pull request to `dev`, `staging` or `main` | `.github/workflows/ci.yml` | `test`, `docker-smoke` | Lint (ruff), unit tests (pytest), Docker build, start the container with a test model, wait for `/ready`, real prediction, bad input gets HTTP 400 |
| Push (merge) to `staging` | `.github/workflows/staging.yml` | `staging-validate` | Builds the release candidate tagged with the commit SHA, starts it with a test model, waits for `/ready`, runs the smoke test and checks the version |
| Push (merge) to `main`, or manual run | `.github/workflows/deploy.yml` | `deploy` | Builds the image, pushes it to ECR tagged with the commit SHA, deploys it to the ECS service, waits for the service to be stable, then runs `scripts/smoke_live.py` against the live URL: waits for `/ready`, checks that `/model-info` shows the version behind `champion`, sends a real prediction, and checks that a bad upload gets HTTP 400 |
| Manual (`workflow_dispatch`, input: dataset version) |   `.github/workflows/ct.yml` |   | Continuous training: pull and validate the data, evaluate the champion, train a candidate, compare, promote or keep, refresh the service, verify with a live prediction |
| Manual (input: model version) |   `.github/workflows/rollback.yml` |   | Move the alias `champion` back to an approved version, refresh the service, verify with a live prediction |

## 3. How to reproduce a deployment

Automatic: merge a pull request into `main`. `deploy.yml` does steps 1 to 5 below. To redeploy without a code change (for example to reload the champion model), open Actions -> deploy -> Run workflow.

1. **Build the image** from the `Dockerfile`, tagged with the full commit SHA: `732898121741.dkr.ecr.eu-north-1.amazonaws.com/drone-bird-app:<sha>`. The ECR repository is immutable, so a tag can be pushed once; a re-run of the same commit reuses the existing image.
2. **Configure the runtime** (section 4): the MLflow variables and the refresh token are set in the ECS task definition, never baked into the image.
3. **Update the ECS service:** the workflow reads the service's current task definition, replaces the image with the new tag, registers a new revision and updates the service `drone-bird-service` in cluster `dronw-birs-cluster`, then waits until it is stable.
4. **Wait until `/ready` answers 200** through the production URL.
5. **Smoke test the live URL:** `GET /model-info` must show the expected `model_version` (the version behind `champion` in the registry), and `POST /predict` with a sample image must return a label.

By hand (same result):

```bash
aws ecr get-login-password --region eu-north-1 | docker login --username AWS --password-stdin 732898121741.dkr.ecr.eu-north-1.amazonaws.com
docker build -t 732898121741.dkr.ecr.eu-north-1.amazonaws.com/drone-bird-app:<sha> .
docker push 732898121741.dkr.ecr.eu-north-1.amazonaws.com/drone-bird-app:<sha>
# then register a task definition revision with this image and update the service
APP_URL=https://neueljb0y8.execute-api.eu-north-1.amazonaws.com python scripts/smoke_live.py
```

First-time AWS setup (done once, in `eu-north-1`): the ECR repository, the ECS cluster, task definition and service, the application load balancer `drone-bird-alb`, and the API Gateway HTTP API `secure-web` with the routes `ANY /{proxy+}` and `ANY /` pointing to the load balancer.

### Model changes, failures and rollback

- A **promotion** moves the alias `champion` to the new version (`ml/promote.py`). The service then reloads it with `POST /admin/refresh` (or a redeploy), and the workflow verifies the new version with a live prediction.
- **Rollback:** `python ml/promote.py --rollback <version>` (or the rollback workflow), then refresh or redeploy and verify the restored version with a live prediction (`scripts/smoke_live.py` with `EXPECTED_VERSION=<version>`).
- **If the app does not become ready after a model change** (alias missing, network error, corrupt bundle): `/ready` stays at 503 and the workflow fails. The previous task keeps serving while the new one is not healthy (  health check path `/ready` and the rolling deployment settings of the service). Fix: move the alias back to the previous approved version and refresh, or redeploy the previous image.

## 4. Configuration (environment variables and secrets)

| Variable | Purpose | Where it is set |
|---|---|---|
| `PORT` | Port the server listens on (default 8000) | Image default, platform |
| `MODEL_SOURCE` | `mlflow` in production (download the champion), `local` in CI and development | Platform / CI |
| `MODEL_NAME` | Registered model name (`drone-bird-classifier`) | Platform |
| `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD` | Access to the shared MLflow server on DagsHub | Secrets (GitHub Secrets for workflows, ECS task definition for the container) |
| `REFRESH_TOKEN` | Protects `POST /admin/refresh` | Secret |
| `MIN_CONFIDENCE`, `OOD_MARGIN` | Thresholds of the "unknown" answer (defaults 0.85 and 1.0) | Platform (optional) |

GitHub Actions secrets used by `deploy.yml`: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `APP_URL`, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`. The training workflow also needs the DVC / Azure credentials (  names).

The AWS user behind the keys needs permission to push to ECR and to update the ECS service (including passing the task roles to ECS).

## 5. Twelve-factor app

| # | Factor | How this project implements it |
|---|---|---|
| I | Codebase | One Git repository holds code, tests, docs and workflows. Staging and production are deploys of the same codebase, from different branches. |
| II | Dependencies | Declared in `requirements.txt` (runtime) and `requirements-dev.txt` (CI), with pinned versions; installed in the Docker image. CPU-only PyTorch keeps the image slim. Nothing relies on packages installed on the host. |
| III | Config | All settings come from environment variables (section 4). Secrets live in GitHub Secrets and in the ECS task definition, never in Git or in the image (`.dockerignore` excludes data, models and `.env` files). |
| IV | Backing services | The MLflow registry (DagsHub) and the DVC storage (Azure Blob) are attached resources reached by URL and credentials, and can be swapped by changing environment variables. |
| V | Build, release, run | CI builds the image tagged with the commit SHA (build); the image plus the configuration forms a release (task definition revision); ECS runs it. `deploy.yml` only moves a commit that passed the pull request checks forward. |
| VI | Processes | The service is stateless. The model is held in memory after being downloaded at startup; uploaded images are processed in memory and not stored. |
| VII | Port binding | The app is self-contained: uvicorn binds to `$PORT` and serves HTTP itself; the load balancer and API Gateway only route to it. |
| VIII | Concurrency | Scaling is horizontal: more tasks behind the load balancer (ECS desired count). Limited relevance here: one small task is enough for the demo load.   desired count. |
| IX | Disposability | Containers shut down on SIGTERM (`exec uvicorn`), start after downloading a small model bundle, and a health check (`/ready`) keeps unhealthy tasks out of rotation. |
| X | Dev/prod parity | The same image runs in CI, staging validation and production. One intentional gap: CI uses a tiny test model (`MODEL_SOURCE=local`) while production downloads the real champion, so CI never needs secrets. |
| XI | Logs | The app writes one log line per prediction (label, probability, model version, latency) to stdout; the platform collects them.   CloudWatch log group. |
| XII | Admin processes | One-off tasks run as scripts with the same code and config: `ml/train.py`, `ml/promote.py` (including `--rollback`), `dvc pull`, and the refresh endpoint, started by workflows or by hand. |

## 6. Cost and teardown

The load balancer and the ECS task are billed by the hour while they run. Keep them up until grading ends, then delete the ECS service, the load balancer and the API, and the ECR images if no longer needed.   a budget alert is configured in AWS Billing.
