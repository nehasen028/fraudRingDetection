# Fraud Ring Detection — V2.1 Reproducible Python Pipeline

This project contains a fresh, script-based implementation of the V2.1 fraud-ring analysis. It is based on the three supplied notebooks and the retained V2.1 outputs. The notebooks remain historical references; this pipeline runs as ordinary Python files.

## Scope and dataset

The pipeline is configured for the V2_Revised_Dataset_V2_1 data:

- 10,000 customers
- 30,000 transactions
- 307 known fraud-ring members
- 50 known fraud rings

It expects these eight CSV files in `01_Datasets/`:

- `customers.csv`
- `customer_relationships.csv`
- `devices.csv`
- `fraud_rings.csv`
- `ips.csv`
- `merchants.csv`
- `sims.csv`
- `transactions.csv`

The input loader checks the V2.1 row counts, key columns, unique customer IDs, unique ring memberships and ring-member coverage before running the analysis.

## Project structure

```text
Fraud_Ring_Detection/
├── 01_Datasets/
├── 02_Data_Validation/                 # Existing reference outputs; read-only
├── 03_Graph_Analysis/                   # Existing reference outputs; read-only
├── 04_Supervised_Modelling/             # Existing reference outputs; read-only
├── 05_Results_and_Documentation/        # Existing reference outputs; read-only
├── 06_Notebooks/                        # Historical notebooks; not executed
├── Fraud_Ring_Reproducible_Pipeline/    # New, isolated code package
│   ├── src/
│   │   ├── fraud_ring_pipeline/
│   │   │   ├── common.py
│   │   │   ├── unsupervised.py
│   │   │   ├── supervised.py
│   │   │   └── validation.py
│   │   ├── run_pipeline.py
│   │   └── verify_reproducibility.py
│   ├── tests/
│   ├── README_REPRODUCIBLE_PIPELINE.md
│   └── requirements_reproducible_pipeline.txt
└── reproducible_runs/                   # New run folders are created here
```

The code is contained in a separate `Fraud_Ring_Reproducible_Pipeline/` folder and does **not** replace existing source files. The pipeline does **not** write into or delete files from the existing `01_Datasets` through `06_Notebooks` folders. Every run is written to a new, timestamped directory under `reproducible_runs/`. If the requested run directory already exists, the run stops instead of overwriting it. A user-specified run directory inside a protected project folder is rejected.

To keep generated files out of future Git commits, add this one line to the **project-root** `.gitignore` (the `.gitignore` inside this package does not apply to the project-root run folder):

```gitignore
reproducible_runs/
```

## Install dependencies

Use a clean Python environment. The package versions in `requirements_reproducible_pipeline.txt` were captured from the V2.1 analysis environment.

```bash
python -m venv .venv
```

Activate the virtual environment, then run:

```bash
python -m pip install --upgrade pip
python -m pip install -r Fraud_Ring_Reproducible_Pipeline/requirements_reproducible_pipeline.txt
```

## Run lightweight code tests (before the full analysis)

From the project root, install pytest if it is not already installed:

```bash
python -m pip install -r Fraud_Ring_Reproducible_Pipeline/requirements_dev.txt
```

Then run the package smoke tests:

```bash
PYTHONPATH=Fraud_Ring_Reproducible_Pipeline/src python -m pytest Fraud_Ring_Reproducible_Pipeline/tests -q
```

These tests check graph feature construction, threshold selection, the no-overwrite output-folder guard and the CSV/GraphML comparison utilities. They do not replace the full V2.1 end-to-end run.

## Run the full pipeline

From the project root:

```bash
python Fraud_Ring_Reproducible_Pipeline/src/run_pipeline.py --project-root .
```

The runner executes, in order:

1. V2.1 input checks.
2. Graph A device/IP network construction, weighted and unweighted Louvain communities, evaluation and graph features.
3. Graph B merchant-sharing experiments and edge audit.
4. Transaction-behaviour profiles, nearest neighbours and Graph C threshold comparisons.
5. Baseline and Graph Enhanced modelling datasets (15 and 24 predictors).
6. Group-aware train/validation/test assignments.
7. 14-model, five-fold `StratifiedGroupKFold` screening.
8. Separate logistic and tree-model hyperparameter searches.
9. The separate tuned five-fold CV comparison used in the presentation.
10. Four-model validation comparison and validation-only threshold selection.
11. Final Graph Enhanced Gradient Boosting and Logistic Regression validation/test results, predictions and saved models.
12. A V2.1 validation report and a run manifest with input hashes and environment versions.

The default output path will be similar to:

```text
reproducible_runs/run_20261206_153000_123456/
```

The exact timestamp is generated at run time. An optional `--data-dir` can point to a separate directory containing the same eight input CSVs. An optional `--run-dir` can specify a new output directory, but it must not already exist and cannot be inside the protected data/results/notebook folders.

## Verify a run against the existing V2.1 results

After the run completes, compare it with the retained project outputs:

```bash
python Fraud_Ring_Reproducible_Pipeline/src/verify_reproducibility.py \
  --reference-root . \
  --run-dir reproducible_runs/run_YYYYMMDD_HHMMSS_ffffff
```

Replace the example run-folder name with the actual one printed by the runner.

The comparison report is saved inside that run at:

```text
05_Results_and_Documentation/reproducibility_comparison.csv
```

Status meanings:

- `MATCH`: same CSV values (within the configured numeric tolerance) or same GraphML nodes, edges and edge attributes.
- `DIFFERENT`: a CSV/GraphML mismatch; investigate before treating the run as reproduced.
- `REVIEW`: a presentation headline metric did not match the expected V2.1 value.
- `PRESENT`: the output exists, but the verifier does not use binary equality for figures, ZIP archives, model serialization or text files. Runtime-only columns such as fit time and training time are excluded from CSV equality checks.
- `NO_REFERENCE`: a new run artifact has no corresponding historical file at the same relative path. This is not automatically a failure.

The script also checks the six tuned CV values from the presentation, the Graph A headline figures (including components, edge types, weighted/unweighted modularity, community count and ring containment), and the selected-model validation/test PR-AUC, ROC-AUC, thresholds and confusion-matrix counts. It deliberately keeps the tuned six-row comparison separate from `V2_1_group_aware_cv_summary.csv`, which is the distinct 14-model screening/OOF artifact.

## Stronger repeatability check

To test reproducibility across two fresh runs, run the pipeline twice. Each run receives a different output directory. Compare the second run against the first:

```bash
python Fraud_Ring_Reproducible_Pipeline/src/verify_reproducibility.py \
  --reference-root reproducible_runs/run_FIRST_TIMESTAMP \
  --run-dir reproducible_runs/run_SECOND_TIMESTAMP
```

This compares the generated CSV and GraphML artifacts between the two runs. The presentation metric checks remain active in both runs.

## Expected reference values

The existing group-aware split should be:

| Partition | Customers | Ring members | Rings |
|---|---:|---:|---:|
| Train | 6,388 | 185 | 32 |
| Validation | 1,596 | 43 | 6 |
| Test | 2,016 | 79 | 12 |

The presentation's tuned five-fold mean PR-AUC values are:

| Algorithm | Baseline | Graph Enhanced |
|---|---:|---:|
| Logistic Regression | 0.128232 | 0.172984 |
| Gradient Boosting | 0.154285 | 0.157884 |
| XGBoost | 0.128027 | 0.111012 |

The selected-model validation/test metrics are additionally checked by `verify_reproducibility.py`.

## Runtime and resource notes

The full run includes 14 model/five-fold screening combinations, logistic-regression grid searches and gradient-boosting/XGBoost grid searches. It can take a while and may use substantial CPU and memory, especially on a laptop. The full run should be executed on a machine with adequate memory and CPU; do not interrupt it midway and treat partial outputs as a completed run.

## Reproducibility qualifications

- Random seeds, estimator settings, split logic, feature sets and CV strategy are explicitly set in the scripts.
- The split is checked against the verified V2.1 partition sizes and ring counts; a changed input row order or dataset version that changes the split will stop the run rather than silently substitute a new partition.
- Numerical parity must be demonstrated by running the scripts against the eight actual V2.1 CSVs and inspecting the generated comparison report. This package has not been certified as an exact reproduction until that run has completed successfully.
- PNG appearance, ZIP bytes and `joblib` serialization can vary with software/platform details; compare underlying CSV metrics, graph structure and model predictions rather than requiring byte-identical binaries.
- The earlier random-split experiments in `Archive_Pre_GroupAware_RandomSplit_20261204_034948` are historical results and are not part of this final group-aware pipeline.
- This is a research prototype. It does not create real-time alerts or an operational fraud decision service.
