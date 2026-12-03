"""Train a logistic-regression model for transaction fraud detection."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "generated"
RESULTS_DIR = PROJECT_ROOT / "results" / "logistic_regression"

SEED = 42
TEST_SIZE = 0.25
TRAINING_RUNS = 2
DECISION_THRESHOLD = 0.5

ENTITY_COLUMNS = {
    "customer_id": "customer_transaction_count",
    "sim_id": "sim_transaction_count",
    "device_id": "device_transaction_count",
    "ip_id": "ip_transaction_count",
    "merchant_id": "merchant_transaction_count",
}

NUMERIC_FEATURES = [
    "amount",
    "age",
    "account_age_days",
    *ENTITY_COLUMNS.values(),
]
CATEGORICAL_FEATURES = [
    "nationality",
    "occupation",
    "merchant_category",
    "device_brand",
    "ip_country",
]


def load_transactions() -> pd.DataFrame:
    """Load transactions and join descriptive attributes for related entities."""
    transactions = pd.read_csv(DATA_DIR / "transactions.csv")

    related_data = [
        (
            "customers.csv",
            "customer_id",
            ["age", "nationality", "occupation", "account_age_days"],
        ),
        ("merchants.csv", "merchant_id", ["category"]),
        ("devices.csv", "device_id", ["brand"]),
        ("ips.csv", "ip_id", ["country"]),
    ]

    for filename, key, attributes in related_data:
        lookup = pd.read_csv(DATA_DIR / filename)[[key, *attributes]]
        transactions = transactions.merge(
            lookup,
            on=key,
            how="left",
            validate="many_to_one",
        )

    transactions = transactions.rename(
        columns={
            "category": "merchant_category",
            "brand": "device_brand",
            "country": "ip_country",
        }
    )

    if transactions["is_fraud"].isna().any():
        raise ValueError("The is_fraud target contains missing values.")

    labels = set(transactions["is_fraud"].unique())
    if not labels.issubset({0, 1}):
        raise ValueError(f"Expected binary is_fraud labels, found {labels}.")

    return transactions


def add_entity_frequency_features(
    train_rows: pd.DataFrame,
    test_rows: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add ID-frequency features using training rows only."""
    train_features = train_rows.copy()
    test_features = test_rows.copy()

    for entity_column, feature_column in ENTITY_COLUMNS.items():
        train_counts = train_rows[entity_column].value_counts()
        train_features[feature_column] = (
            train_rows[entity_column].map(train_counts) - 1
        )
        test_features[feature_column] = (
            test_rows[entity_column].map(train_counts).fillna(0)
        )

    return train_features, test_features


def build_model() -> Pipeline:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classification",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def main() -> None:
    if TRAINING_RUNS < 1:
        raise ValueError("TRAINING_RUNS must be at least 1.")

    transactions = load_transactions()
    labels = transactions["is_fraud"].astype(int)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_file = RESULTS_DIR / "logistic_regression_metrics.csv"
    all_metrics = []

    print("LOGISTIC REGRESSION FRAUD DETECTION")
    print(f"Training runs: {TRAINING_RUNS}")
    print(f"Split per run: {1 - TEST_SIZE:.0%} train / {TEST_SIZE:.0%} test")

    for run_number in range(1, TRAINING_RUNS + 1):
        run_seed = SEED + run_number - 1
        train_indices, test_indices = train_test_split(
            transactions.index,
            test_size=TEST_SIZE,
            random_state=run_seed,
            stratify=labels,
        )
        train_rows, test_rows = add_entity_frequency_features(
            transactions.loc[train_indices],
            transactions.loc[test_indices],
        )

        model = build_model()
        model.fit(
            train_rows[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
            labels.loc[train_indices],
        )

        fraud_scores = model.predict_proba(
            test_rows[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
        )[:, 1]
        predictions = (fraud_scores >= DECISION_THRESHOLD).astype(int)
        y_test = labels.loc[test_indices]

        metrics = {
            "run": run_number,
            "random_state": run_seed,
            "model": "LogisticRegression",
            "train_test_split": "75/25",
            "train_rows": len(train_indices),
            "test_rows": len(test_indices),
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, fraud_scores),
            "decision_threshold": DECISION_THRESHOLD,
        }
        all_metrics.append(metrics)

        predictions_file = (
            RESULTS_DIR / f"logistic_regression_predictions_run_{run_number}.csv"
        )
        model_file = (
            RESULTS_DIR / f"logistic_regression_fraud_model_run_{run_number}.joblib"
        )
        pd.DataFrame(
            {
                "transaction_id": transactions.loc[test_indices, "transaction_id"],
                "true_label": y_test,
                "predicted_label": predictions,
                "fraud_probability": fraud_scores,
            }
        ).to_csv(predictions_file, index=False)
        joblib.dump(model, model_file)

        print(f"\nRun {run_number}/{TRAINING_RUNS} (seed={run_seed})")
        for metric, value in metrics.items():
            if metric in {"accuracy", "precision", "recall", "f1", "roc_auc"}:
                print(f"{metric.replace('_', ' ').title():<20} {value:.4f}")
        print("Confusion matrix (rows=true, columns=predicted):")
        print(confusion_matrix(y_test, predictions))
        print(f"Saved predictions: {predictions_file}")
        print(f"Saved model:       {model_file}")

    pd.DataFrame(all_metrics).to_csv(metrics_file, index=False)
    print(f"\nSaved metrics for all runs: {metrics_file}")


if __name__ == "__main__":
    main()