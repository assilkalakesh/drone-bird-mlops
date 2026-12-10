\# ML Experiments and Model Promotion



\## 1. Overview



This project uses MLflow Tracking and the MLflow Model Registry to track experiments, compare candidate models, and manage the approved production model.



The registered model is:



\- \*\*Model name:\*\* `drone-bird-classifier`

\- \*\*Production alias:\*\* `champion`

\- \*\*Primary evaluation metric:\*\* `test\_balanced\_accuracy`



The `champion` alias identifies the model version approved for inference.



\## 2. Experiment Tracking



Experiments are tracked using MLflow hosted through DagsHub.



Each training run records:



\- Dataset version.

\- DVC dataset hash.

\- Git commit SHA.

\- Training hyperparameters.

\- Validation and test metrics.

\- Model artifacts.

\- Evaluation results.



This makes experiments reproducible and allows model versions to be compared using recorded evidence.



\## 3. Dataset Versions



Two dataset snapshots are used:



| Dataset | Training images | Validation images | Test images | Total |

|---|---:|---:|---:|---:|

| v1 | 13,002 | 3,443 | 3,443 | 19,888 |

| v2 | 16,066 | 3,443 | 3,443 | 22,952 |



Dataset v2 introduces additional Source B images into the training split.



The validation and test splits remain unchanged between versions. This allows comparisons using the same held-out evaluation data.



The held-out split fingerprint is:



`955994ed7186ba44c6f7ccf52490c59cfdcb01be28b0e69b0a79e9839519be59`



Dataset details and DVC hashes are documented in \[README\_data.md](README\_data.md).



\## 4. Evaluation Metric



The primary metric is \*\*balanced accuracy\*\*.



Balanced accuracy is appropriate because it calculates the average recall across classes, helping evaluate performance without allowing a larger class to dominate the result.



The promotion process also records additional evaluation information, including model metrics and validation results.



The model must satisfy both promotion conditions:



1\. Its test balanced accuracy must meet the minimum quality floor of `0.96`.

2\. It must improve on the current champion by at least `0.002`.



The candidate and champion must be evaluated on the same held-out split.



\## 5. Promotion Rules



The continuous-training workflow uses the following configuration:



| Setting | Value |

|---|---:|

| Primary metric | `test\_balanced\_accuracy` |

| Quality floor | `0.96` |

| Minimum improvement | `0.002` |

| MLflow alias | `champion` |

| Automatic promotion | Enabled in the CT workflow |



A candidate is promoted only when it satisfies the quality requirements and improves sufficiently over the current champion.



If the candidate fails either condition, the existing champion remains unchanged.



The promotion process records the decision and its reason in MLflow.



\## 6. Experiment Results



\### Baseline and approved candidate



| Model | Dataset | Test balanced accuracy | Result |

|---|---|---:|---|

| Baseline v1 | v1 | 0.9662 | Earlier model |

| Candidate v2 | v2 | 0.9884 | Promoted |

&#x20;

Model version 2 became the approved champion because it achieved a higher test balanced accuracy and satisfied the promotion requirements.



\### Continuous-training rejection example



A later continuous-training run evaluated a v1 candidate against the existing v2 champion.



\*\*Run name:\*\* `ct-v1-48551232336`



\*\*Run ID:\*\* `2af7a662b1534b6ab0de4e6adc3d6d3f`



| Item | Test balanced accuracy |

|---|---:|

| Current champion v2 | 0.9884 |

| New v1 candidate | 0.9662 |

| Difference | -0.0222 |



The candidate was rejected because it did not improve over the existing champion by the required minimum of `0.002`.



The existing champion remained model version 2.



This demonstrates that the continuous-training workflow does not automatically replace a better approved model with a weaker candidate.



\## 7. Continuous Training Workflow



The GitHub Actions workflow is located at:



`.github/workflows/ct.yml`



It is manually triggered using `workflow\_dispatch` and accepts a dataset-version input (`v1` or `v2`).



The workflow performs the following steps:



1\. Checks out the repository.

2\. Installs the required Python and ML dependencies.

3\. Validates the required Azure and MLflow credentials.

4\. Runs code checks and automated tests.

5\. Retrieves the selected dataset using DVC.

6\. Verifies that the selected dataset is available.

7\. Trains and evaluates a candidate model.

8\. Compares the candidate against the current champion.

9\. Promotes the candidate if all quality requirements pass, or retains the existing champion otherwise.

10\. Reports the training run and promotion decision.



The workflow uses GitHub Actions secrets for authentication. Secret values are not stored in the repository.



\## 8. Rollback



The project also tests changing the MLflow champion alias to an earlier model version and restoring the previous champion.



The tested rollback sequence was:



\- Champion version 2 changed to version 1.

\- Champion version 1 restored to version 2.



The rollback audit run ID was:



`4e016846c0e44385b2f8ae31d7ac7406`



This demonstrates that a previously registered model version can be restored as the champion.



The inference application can then refresh its loaded model through its protected model-refresh endpoint.



\## 9. Conclusion



The experiment-tracking and continuous-training process provides:



\- Reproducible experiment records.

\- Versioned datasets and model artifacts.

\- Consistent held-out evaluation.

\- Explicit model quality requirements.

\- Controlled promotion decisions.

\- Retention of the existing champion when a candidate performs worse.

\- A tested model-version rollback procedure.



The MLflow `champion` alias provides a clear reference to the approved model used by the inference application.

