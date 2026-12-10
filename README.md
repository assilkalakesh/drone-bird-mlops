# Drone vs Bird Classifier

A machine-learning application that classifies uploaded images as **bird**, **drone**, or **unknown** using a trained image-classification model.

The project combines machine learning, experiment tracking, dataset versioning, containerization, automated testing, and continuous training.

## Project Architecture

- **FastAPI:** Serves the prediction API and application interface.
- **PyTorch:** Implements the image-classification model.
- **MLflow / DagsHub:** Tracks experiments and manages registered model versions.
- **DVC / Azure Blob Storage:** Versions and stores datasets.
- **Docker:** Packages the inference application.
- **GitHub Actions:** Automates CI, staging validation, and continuous training.

## Repository Structure

```text
drone-bird-mlops/
├── .github/
│   └── workflows/
│       ├── ci.yml
│       ├── staging.yml
│       └── ct.yml
├── app/
├── ml/
│   ├── train.py
│   ├── promote.py
│   ├── README_data.md
│   └── README_experiments.md
├── tests/
├── data/
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── requirements-dev.txt
├── DEPLOYMENT.md
└── README.md
```

## Git Branching Strategy

The project follows a feature-branch workflow:

- `feature/*` branches are created from `dev`.
- Pull requests merge feature branches into `dev`.
- Changes are promoted from `dev` to `staging`.
- Validated releases are promoted from `staging` to `main`.

GitHub Actions validates pull requests targeting the long-lived branches.

## Dataset Management

Datasets are versioned using DVC and stored in Azure Blob Storage.

- **v1:** Initial dataset.
- **v2:** Expanded training dataset containing additional images.

The validation and test splits are kept consistent to support fair model comparisons.

See [Dataset Documentation](ml/README_data.md).

## Experiment Tracking and Model Registry

MLflow hosted through DagsHub tracks training experiments, parameters, metrics, and model artifacts.

- **Model name:** `drone-bird-classifier`
- **Production alias:** `champion`

The inference application loads the approved model through this alias.

See [Experiment Documentation](ml/README_experiments.md).

## Application API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application interface |
| GET | `/health` | Liveness check |
| GET | `/ready` | Model readiness check |
| GET | `/model-info` | Loaded model information |
| POST | `/predict` | Image classification |
| POST | `/admin/refresh` | Protected model refresh |

## Running with Docker

Build the application image:

```bash
docker build -t drone-bird-mlops .
```

Run the container with the required MLflow runtime configuration:

```bash
docker run -p 8000:8000 \
  -e MODEL_SOURCE=mlflow \
  -e MLFLOW_TRACKING_URI="YOUR_MLFLOW_TRACKING_URI" \
  -e MLFLOW_TRACKING_USERNAME="YOUR_USERNAME" \
  -e MLFLOW_TRACKING_PASSWORD="YOUR_PASSWORD" \
  drone-bird-mlops
```

Credentials must be provided securely and must not be committed to Git.

See [Deployment Documentation](DEPLOYMENT.md).

## Continuous Integration and Training

The GitHub Actions workflows include:

- **CI:** Runs code checks and automated tests, builds the Docker image, and performs container smoke tests.
- **Staging:** Builds and validates a release-candidate image.
- **Continuous Training:** Retrieves a selected DVC dataset version, trains a candidate, evaluates it, and applies the model-promotion rules.

Cloud infrastructure and production deployment are managed separately through the project's CD workflow.

## Model Governance

A candidate is promoted only if it satisfies the configured quality floor and minimum improvement over the current champion.

If the candidate fails the promotion requirements, the existing champion is retained.

The project also includes a tested model-version rollback procedure.

## Documentation

- [Deployment Guide](DEPLOYMENT.md)
- [Dataset Documentation](ml/README_data.md)
- [Experiment Documentation](ml/README_experiments.md)

## Security

- Credentials are stored in GitHub Actions secrets or supplied through runtime configuration.
- Dataset and model artifacts are managed outside the application image.
- The Docker container runs as a non-root user.
- Administrative model refresh is protected by a token.
- Secret configuration files are excluded from version control.