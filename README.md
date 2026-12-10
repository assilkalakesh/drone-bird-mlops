# \# Drone vs Bird Classifier

# 

# A machine-learning application that classifies uploaded images as \*\*bird\*\*, \*\*drone\*\*, or \*\*unknown\*\* using a trained image-classification model.

# 

# The project combines machine learning, experiment tracking, dataset versioning, containerization, automated testing, and continuous training.

# 

# \## 1. Project Architecture

# 

# The project consists of:

# 

# \- \*\*FastAPI:\*\* Serves the prediction API and application interface.

# \- \*\*PyTorch:\*\* Implements the image-classification model.

# \- \*\*MLflow / DagsHub:\*\* Tracks experiments and manages registered model versions.

# \- \*\*DVC / Azure Blob Storage:\*\* Versions and stores datasets.

# \- \*\*Docker:\*\* Packages the inference application.

# \- \*\*GitHub Actions:\*\* Automates CI, staging validation, and continuous training.

# 

# \## 2. Repository Structure

# 

# ```text

# drone-bird-mlops/

# ├── .github/

# │   └── workflows/

# │       ├── ci.yml

# │       ├── staging.yml

# │       └── ct.yml

# ├── app/

# │   ├── api.py

# │   └── inference.py

# ├── ml/

# │   ├── train.py

# │   ├── promote.py

# │   ├── README\_data.md

# │   └── README\_experiments.md

# ├── tests/

# ├── data/

# ├── Dockerfile

# ├── .dockerignore

# ├── requirements.txt

# ├── requirements-dev.txt

# ├── DEPLOYMENT.md

# └── README.md

# ```

# 

# \## 3. Git Branching Strategy

# 

# The project follows a feature-branch workflow:

# 

# \- `feature/\*` branches are created from `dev`.

# \- Pull requests merge feature branches into `dev`.

# \- Changes are promoted from `dev` to `staging`.

# \- Validated releases are promoted from `staging` to `main`.

# 

# GitHub Actions validates pull requests targeting the long-lived branches.

# 

# The staging workflow validates release candidates when changes are pushed to `staging`.

# 

# \## 4. Dataset Management

# 

# Datasets are versioned using DVC and stored in Azure Blob Storage.

# 

# Two dataset snapshots are maintained:

# 

# \- \*\*v1:\*\* Initial dataset.

# \- \*\*v2:\*\* Expanded training dataset containing additional images.

# 

# The validation and test splits are kept consistent to support fair model comparisons.

# 

# See \[Dataset Documentation](ml/README\_data.md) for dataset sources, preprocessing, split design, versions, and DVC hashes.

# 

# \## 5. Experiment Tracking and Model Registry

# 

# MLflow hosted through DagsHub tracks training experiments, parameters, metrics, and model artifacts.

# 

# The registered model is:

# 

# \- \*\*Name:\*\* `drone-bird-classifier`

# \- \*\*Production alias:\*\* `champion`

# 

# The inference application loads the approved model through this alias.

# 

# See \[Experiment Documentation](ml/README\_experiments.md) for evaluation results, promotion rules, continuous-training decisions, and rollback evidence.

# 

# \## 6. Application API

# 

# | Method | Endpoint | Description |

# |---|---|---|

# | GET | `/` | Application interface |

# | GET | `/health` | Liveness check |

# | GET | `/ready` | Model readiness check |

# | GET | `/model-info` | Loaded model information |

# | POST | `/predict` | Image classification |

# | POST | `/admin/refresh` | Protected model refresh |

# 

# The prediction response includes the predicted label, confidence, and model version.

# 

# \## 7. Running with Docker

# 

# Build the application image:

# 

# ```bash

# docker build -t drone-bird-mlops .

# ```

# 

# Run the container with the required MLflow runtime configuration:

# 

# ```bash

# docker run -p 8000:8000 \\

# &#x20; -e MODEL\_SOURCE=mlflow \\

# &#x20; -e MLFLOW\_TRACKING\_URI="YOUR\_MLFLOW\_TRACKING\_URI" \\

# &#x20; -e MLFLOW\_TRACKING\_USERNAME="YOUR\_USERNAME" \\

# &#x20; -e MLFLOW\_TRACKING\_PASSWORD="YOUR\_PASSWORD" \\

# &#x20; drone-bird-mlops

# ```

# 

# Credentials must be provided securely and must not be committed to Git.

# 

# See \[Deployment Documentation](DEPLOYMENT.md) for configuration, API usage, Docker details, readiness, model refresh, and the twelve-factor principles.

# 

# \## 8. Continuous Integration and Deployment

# 

# The GitHub Actions workflows include:

# 

# \- \*\*CI:\*\* Runs code checks and automated tests, builds the Docker image, and performs container smoke tests.

# \- \*\*Staging:\*\* Builds and validates a release-candidate image.

# \- \*\*Continuous Training:\*\* Retrieves a selected DVC dataset version, trains a candidate, evaluates it, and applies the model-promotion rules.

# 

# Cloud infrastructure and production deployment are managed separately through the project's CD workflow.

# 

# \## 9. Continuous Training and Model Governance

# 

# The continuous-training workflow can be manually triggered with a selected dataset version.

# 

# A candidate is promoted only if it satisfies the configured quality floor and minimum improvement over the current champion.

# 

# If the candidate fails the promotion requirements, the existing champion is retained.

# 

# The project also includes a tested model-version rollback procedure.

# 

# \## 10. Documentation

# 

# | Document | Contents |

# |---|---|

# | \[DEPLOYMENT.md](DEPLOYMENT.md) | Docker, configuration, API, readiness, and twelve-factor principles |

# | \[ml/README\_data.md](ml/README\_data.md) | Dataset sources, preprocessing, DVC versions, and splits |

# | \[ml/README\_experiments.md](ml/README\_experiments.md) | MLflow experiments, metrics, promotion rules, and rollback |

# 

# \## 11. Security

# 

# \- Credentials are stored in GitHub Actions secrets or supplied through runtime configuration.

# \- Dataset and model artifacts are managed outside the application image.

# \- The Docker container runs as a non-root user.

# \- Administrative model refresh is protected by a token.

# \- Secret configuration files are excluded from version control.

