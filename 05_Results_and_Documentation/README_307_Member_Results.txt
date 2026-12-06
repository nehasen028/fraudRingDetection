FRAUD RING DETECTION - 307-MEMBER V2.1 PROJECT

DATASET
- Customers: 10,000
- Transactions: 30,000
- Fraud ring members: 307
- Fraud rings: 50

GROUP-AWARE SPLIT
- Training: 6,388 customers; 185 ring members; 32 rings
- Validation: 1,596 customers; 43 ring members; 6 rings
- Test: 2,016 customers; 79 ring members; 12 rings

TUNED FIVE-FOLD GROUP-AWARE CROSS-VALIDATION
Best mean PR-AUC across the tested hyperparameter settings:

- Gradient Boosting: Baseline 0.1543; Graph Enhanced 0.1579; change +2.3%
- Logistic Regression: Baseline 0.1282; Graph Enhanced 0.1730; change +34.9%
- XGBoost: Baseline 0.1280; Graph Enhanced 0.1110; change -13.3%

Interpretation:
Graph features improved Logistic Regression substantially and
Gradient Boosting slightly, but reduced XGBoost performance.
The benefit of graph features depends on the algorithm.

These are the tuned five-fold training comparisons presented
in the interim review. They are distinct from the separately
saved V2_1_group_aware_cv_summary.csv output.

VALIDATION AND TEST
The shortlisted graph-enhanced models were evaluated using
thresholds selected on the validation dataset. The held-out
test results are stored in the accompanying metrics CSV files.

The validation and test metrics, predictions, thresholds,
cross-validation outputs and tuning results are retained
as separate files in this folder.

GRAPH ANALYSIS
This folder also contains community-size summaries,
fraud-ring community distribution and community-level
ring evaluation outputs.

DATASET VERSION
V2_Revised_Dataset_V2_1
307 ring members and 50 fraud rings.