# AI-Powered Fraud Ring Detection

A project to identify potential fraud rings using customer
relationship graphs, community detection and supervised
machine learning.

## Final dataset: V2.1

- Customers: 10,000
- Transactions: 30,000
- Known fraud ring members: 307
- Known fraud rings: 50

## Graph analysis

- Customer nodes: 10,000
- Graph edges: 13,469
- Louvain communities: 1,405
- Isolated customers: 661
- Rings fully contained in one community: 40 of 50
- Rings split across communities: 10
- Communities containing known ring members: 41
- Mixed communities: 16

Known ring labels were used for evaluation, not to construct
the graph or detect the communities.

## Group-aware data split

| Partition | Customers | Ring members | Rings |
|---|---:|---:|---:|
| Train | 6,388 | 185 | 32 |
| Validation | 1,596 | 43 | 6 |
| Test | 2,016 | 79 | 12 |

Known fraud rings are kept within a single partition.

## Tuned five-fold group-aware cross-validation

Mean PR-AUC from the saved hyperparameter tuning results:

| Model | Baseline | Graph Enhanced | Change |
|---|---:|---:|---:|
| Logistic Regression | 0.1282 | 0.1730 | +34.9% |
| Gradient Boosting | 0.1543 | 0.1579 | +2.3% |
| XGBoost | 0.1280 | 0.1110 | -13.3% |

Graph features did not improve every algorithm.

## Held-out test results

Both models use thresholds selected on the validation dataset.

| Metric | Graph Enhanced Gradient Boosting | Graph Enhanced Logistic Regression |
|---|---:|---:|
| Threshold | 0.1666 | 0.8830 |
| PR-AUC | 0.1681 | 0.2782 |
| ROC-AUC | 0.8274 | 0.8338 |
| Precision | 22.73% | 37.21% |
| Recall | 6.33% | 20.25% |
| F1 | 0.0990 | 0.2623 |
| FPR | 0.88% | 1.39% |
| TP / FP / FN / TN | 5 / 17 / 74 / 1,920 | 16 / 27 / 63 / 1,910 |

The untouched test set contains 2,016 customers, including
79 known ring members from 12 rings.

## Repository structure

- `01_Datasets/` — final raw datasets
- `02_Data_Validation/` — data and split validation
- `03_Graph_Analysis/` — graph construction, communities and charts
- `04_Supervised_Modelling/` — modelling datasets, models,
  tuning and saved predictions
- `05_Results_and_Documentation/` — metrics and project results
- `06_Notebooks/` — notebooks pending final review

## Other project material

The existing `presentations/`, `projectDocuments/` and `src/`
folders are retained from the previous repository structure.

The presentation folder is not replaced in this update.

## Reproducibility note

This repository includes saved datasets, graph outputs,
model artifacts, tuning results and predictions.

The end-to-end notebook is still under review. Exact
independent reproduction of every saved output has not yet
been certified.

## Dataset version

`V2_Revised_Dataset_V2_1` — 307 ring members, 50 rings.

<!-- BEGIN REPRODUCIBLE V2.1 PIPELINE -->
## Reproducible V2.1 Python Pipeline

The reproducible Python implementation, requirements, tests, and detailed
instructions are in `Fraud_Ring_Reproducible_Pipeline/`.

Install the pipeline dependencies from the repository root:

```bash
pip install -r Fraud_Ring_Reproducible_Pipeline/requirements_reproducible_pipeline.txt
```

Run the complete pipeline from the repository root:

```bash
python Fraud_Ring_Reproducible_Pipeline/src/run_pipeline.py --project-root .
```

Each execution writes its outputs to a new timestamped folder under
`reproducible_runs/`. Existing numbered project folders are not overwritten.

To verify a run against the reference project outputs:

```bash
python Fraud_Ring_Reproducible_Pipeline/src/verify_reproducibility.py --reference-root . --run-dir reproducible_runs/YOUR_RUN_FOLDER
```

The package's `README_REPRODUCIBLE_PIPELINE.md` contains further details.
The versioned ZIP release is available under `releases/`.
<!-- END REPRODUCIBLE V2.1 PIPELINE -->
