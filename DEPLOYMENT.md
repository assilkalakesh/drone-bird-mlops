\# Deployment and Application Configuration



\## 1. Application Overview



The Drone vs Bird Classifier is a FastAPI application that serves predictions using an approved machine-learning model registered in MLflow.



The application loads the model associated with the `champion` alias from the MLflow Model Registry. It resolves the alias to a concrete model version and exposes the loaded version through the API.



The application is packaged using Docker. The production container does not include datasets or trained model files; it retrieves the approved model from MLflow at runtime.



\## 2. Application Architecture



The main components are:



\- \*\*FastAPI:\*\* Provides the prediction and model-management endpoints.

\- \*\*MLflow Model Registry:\*\* Stores model versions and identifies the approved model through the `champion` alias.

\- \*\*DagsHub:\*\* Hosts the MLflow tracking server and model registry.

\- \*\*Docker:\*\* Packages the application and its runtime dependencies.

\- \*\*GitHub Actions:\*\* Runs continuous integration, staging validation, and continuous-training workflows.

\- \*\*Azure Blob Storage:\*\* Stores versioned datasets managed through DVC.



The production deployment and cloud infrastructure are handled separately through the project's CD and deployment workflow.



\## 3. Docker Configuration



The production Dockerfile uses Python 3.11 slim as its base image.



Important characteristics:



\- Installs CPU-only PyTorch dependencies.

\- Installs the application runtime requirements.

\- Copies the application code without including training datasets or development files.

\- Runs the application as a non-root user.

\- Exposes port `8000`.

\- Includes a health check using the readiness endpoint.



Build the image:



```bash

docker build -t drone-bird-mlops .

```



Run the container with the required runtime configuration:



```bash

docker run -p 8000:8000 \\

&#x20; -e MODEL\_SOURCE=mlflow \\

&#x20; -e MLFLOW\_TRACKING\_URI="YOUR\_MLFLOW\_TRACKING\_URI" \\

&#x20; -e MLFLOW\_TRACKING\_USERNAME="YOUR\_USERNAME" \\

&#x20; -e MLFLOW\_TRACKING\_PASSWORD="YOUR\_PASSWORD" \\

&#x20; drone-bird-mlops

```



Credentials must be supplied securely at runtime. They must not be committed to Git or embedded in the Docker image.



\## 4. Runtime Configuration



The application uses environment variables to separate configuration from application code.



| Variable | Purpose |

|---|---|

| `MODEL\_SOURCE` | Selects the model source. Production uses `mlflow`. |

| `MODEL\_NAME` | MLflow registered model name. |

| `MODEL\_ALIAS` | Alias used to select the approved model, normally `champion`. |

| `MLFLOW\_TRACKING\_URI` | MLflow tracking and registry endpoint. |

| `MLFLOW\_TRACKING\_USERNAME` | MLflow authentication username. |

| `MLFLOW\_TRACKING\_PASSWORD` | MLflow authentication password. |

| `PORT` | Application listening port; defaults to `8000`. |

| `REFRESH\_TOKEN` | Protects the administrative model-refresh endpoint. |



For local testing, the application also supports an explicitly configured local model source and model paths.



Production credentials and administrative tokens must be provided through the deployment environment's secure configuration mechanism.



\## 5. API Endpoints



| Method | Endpoint | Purpose |

|---|---|---|

| GET | `/` | Application interface. |

| GET | `/health` | Liveness check. |

| GET | `/ready` | Readiness check; succeeds when a model is loaded. |

| GET | `/model-info` | Returns information about the loaded model and version. |

| POST | `/predict` | Accepts an image and returns a classification result. |

| POST | `/admin/refresh` | Protected endpoint to reload the approved model. |



\### Prediction



The `/predict` endpoint accepts an uploaded image and returns information including:



\- Predicted label (`bird`, `drone`, or `unknown`).

\- Confidence score.

\- Class probabilities.

\- Model version used for the prediction.

\- Inference latency.

\- Additional classification and out-of-distribution information.



Example request:



```bash

curl -X POST http://localhost:8000/predict \\

&#x20; -F "file=@sample.png"

```



\### Model Information



```bash

curl http://localhost:8000/model-info

```



This endpoint makes it possible to verify which model version is currently serving predictions.



\## 6. Model Loading and Readiness



At application startup, the inference service:



1\. Connects to the MLflow Model Registry.

2\. Resolves the configured model alias (`champion`).

3\. Retrieves the corresponding concrete model version.

4\. Downloads the required model artifacts.

5\. Loads and validates the model.

6\. Marks the service ready only after successful loading.



If the approved model cannot be loaded, `/ready` does not report the application as ready.



This prevents the service from accepting predictions before a valid model is available.



\## 7. Model Refresh and Rollback



The application provides a protected `/admin/refresh` endpoint.



After the MLflow `champion` alias changes, an authorized request can instruct the running application to resolve the alias again and load the newly approved version.



Example:



```bash

curl -X POST http://localhost:8000/admin/refresh \\

&#x20; -H "x-refresh-token: YOUR\_REFRESH\_TOKEN"

```



The endpoint returns the previous and newly loaded model versions.



If loading the new model fails, the application retains the previously loaded model rather than replacing it with an invalid model.



The `/model-info` endpoint can then be used to verify the version currently serving predictions.



\## 8. Twelve-Factor App Principles



| Factor | Application of the principle |

|---|---|

| 1. Codebase | Application code, tests, documentation, and workflows are maintained in one Git repository. |

| 2. Dependencies | Python dependencies are declared in requirements files and installed during the Docker build. |

| 3. Config | Runtime configuration and credentials are supplied through environment variables rather than hardcoded values. |

| 4. Backing services | MLflow/DagsHub provides model tracking and registry services; Azure Blob Storage provides DVC dataset storage. These are accessed as external services. |

| 5. Build, release, run | Docker builds the application image, while runtime configuration is supplied separately when the container starts. |

| 6. Processes | The API runs as a service process. The loaded model is held in application memory, while model artifacts are retrieved from MLflow. |

| 7. Port binding |

