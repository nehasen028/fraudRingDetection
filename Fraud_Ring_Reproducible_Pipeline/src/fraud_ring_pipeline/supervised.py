from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .common import ADVANCED_GRAPH_FEATURES, BASELINE_FEATURES, SEED


def _preprocessor(features: list[str]) -> ColumnTransformer:
    categorical = [c for c in ["nationality", "occupation"] if c in features]
    numerical = [c for c in features if c not in categorical]
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numerical),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])


def _make_pipeline(features: list[str], estimator) -> Pipeline:
    return Pipeline([
        ("preprocessor", _preprocessor(features)),
        ("model", estimator),
    ])


def _create_group_assignments(customers: pd.DataFrame, rings: pd.DataFrame) -> pd.DataFrame:
    assignments = customers[["customer_id"]].copy()
    assignments["customer_id"] = assignments["customer_id"].astype(str)
    ring_map = rings[["customer_id", "fraud_ring_id"]].copy()
    ring_map["customer_id"] = ring_map["customer_id"].astype(str)
    assignments = assignments.merge(ring_map, on="customer_id", how="left", validate="one_to_one")
    assignments["is_fraud_ring"] = assignments["fraud_ring_id"].notna().astype(int)
    # Retains the exact group-id construction used in the V2.1 notebook.
    assignments["group_id"] = np.where(
        assignments["is_fraud_ring"] == 1,
        "RING_" + assignments["fraud_ring_id"].astype(str),
        "NONRING_" + assignments["customer_id"].astype(str),
    )

    first_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    remaining_idx, test_idx = next(first_split.split(assignments, groups=assignments["group_id"]))
    assignments["split"] = "remaining"
    assignments.loc[test_idx, "split"] = "test"

    remaining = assignments.iloc[remaining_idx]
    second_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_rel, valid_rel = next(second_split.split(remaining, groups=remaining["group_id"]))
    assignments.loc[remaining.index[valid_rel], "split"] = "validation"
    assignments.loc[remaining.index[train_rel], "split"] = "train"

    ring_split_count = (
        assignments.dropna(subset=["fraud_ring_id"])
        .groupby("fraud_ring_id")["split"].nunique()
    )
    if (ring_split_count > 1).any():
        raise ValueError("At least one known fraud ring was split across partitions.")
    expected = {
        "train": (6388, 185, 32),
        "validation": (1596, 43, 6),
        "test": (2016, 79, 12),
    }
    for name, (n_customers, n_members, n_rings) in expected.items():
        part = assignments[assignments["split"] == name]
        actual = (len(part), int(part["is_fraud_ring"].sum()), int(part["fraud_ring_id"].nunique()))
        if actual != (n_customers, n_members, n_rings):
            raise ValueError(
                f"The regenerated {name} partition differs from the verified V2.1 split. "
                f"Expected {(n_customers, n_members, n_rings)}, found {actual}. "
                "Do not continue; check input row order and dataset version."
            )
    return assignments


def _build_modelling_datasets(
    customers: pd.DataFrame,
    transactions: pd.DataFrame,
    rings: pd.DataFrame,
    graph_features: pd.DataFrame,
    assignments: pd.DataFrame,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    customer_model = customers.copy()
    customer_model["customer_id"] = customer_model["customer_id"].astype(str)
    ring_customer_ids = set(rings["customer_id"].astype(str))
    customer_model["is_fraud_ring"] = customer_model["customer_id"].isin(ring_customer_ids).astype(int)

    tx = transactions.copy()
    tx["customer_id"] = tx["customer_id"].astype(str)
    txn_features = tx.groupby("customer_id").agg(
        transaction_count=("transaction_id", "count"),
        average_transaction_amount=("amount", "mean"),
        median_transaction_amount=("amount", "median"),
        maximum_transaction_amount=("amount", "max"),
        transaction_amount_std=("amount", "std"),
        distinct_merchants=("merchant_id", "nunique"),
    ).reset_index()

    graph = graph_features.copy()
    graph["customer_id"] = graph["customer_id"].astype(str)
    if graph["customer_id"].duplicated().any():
        raise ValueError("Graph feature file has duplicate customer IDs.")
    model = customer_model.merge(txn_features, on="customer_id", how="left", validate="one_to_one")
    model = model.merge(graph, on="customer_id", how="left", validate="one_to_one")
    model["transaction_count"] = model["transaction_count"].fillna(0)
    model["distinct_merchants"] = model["distinct_merchants"].fillna(0)
    model = model.drop(columns=["community_id"])

    if len(model) != 10_000 or model["customer_id"].nunique() != 10_000:
        raise ValueError("Customer-level modelling dataset is not 10,000 unique customers.")
    if model["is_fraud_ring"].sum() != 307:
        raise ValueError("Customer-level target must contain 307 positive labels.")
    model.drop(columns=["customer_id"]).to_csv(out_dir / "customer_level_modelling_dataset.csv", index=False)

    combined = model.merge(
        assignments[["customer_id", "fraud_ring_id", "group_id", "split", "is_fraud_ring"]],
        on="customer_id", how="left", suffixes=("_model", "_split"), validate="one_to_one",
    )
    if not combined["is_fraud_ring_model"].equals(combined["is_fraud_ring_split"]):
        raise ValueError("Target labels differ between model data and group assignments.")
    combined = combined.drop(columns=["is_fraud_ring_model"]).rename(columns={"is_fraud_ring_split": "is_fraud_ring"})
    combined["has_transactions"] = (combined["transaction_count"] > 0).astype(int)

    baseline_columns = [
        "age", "nationality", "occupation", "account_age_days",
        "transaction_count", "average_transaction_amount", "median_transaction_amount",
        "maximum_transaction_amount", "transaction_amount_std", "distinct_merchants",
        "has_transactions", "shared_device_other_customer_count", "shared_ip_other_customer_count",
        "shared_device_is_shared", "shared_ip_is_shared",
    ]
    enhanced_columns = baseline_columns + ADVANCED_GRAPH_FEATURES
    metadata = ["customer_id", "fraud_ring_id", "group_id", "split", "is_fraud_ring"]
    absent = [c for c in enhanced_columns + metadata if c not in combined.columns]
    if absent:
        raise ValueError(f"Missing required modelling columns: {absent}")

    baseline = combined[metadata + baseline_columns].copy()
    enhanced = combined[metadata + enhanced_columns].copy()
    if len(baseline) != 10_000 or len(enhanced) != 10_000:
        raise ValueError("Baseline and enhanced datasets must each contain 10,000 rows.")
    if baseline["customer_id"].tolist() != enhanced["customer_id"].tolist():
        raise ValueError("Baseline and enhanced customer order differs.")
    if not baseline["is_fraud_ring"].equals(enhanced["is_fraud_ring"]):
        raise ValueError("Baseline and enhanced labels differ.")
    baseline.to_csv(out_dir / "V2_1_baseline_group_aware_dataset.csv", index=False)
    enhanced.to_csv(out_dir / "V2_1_graph_enhanced_group_aware_dataset.csv", index=False)
    return baseline, enhanced, combined


def _score_vector(pipeline: Pipeline, X: pd.DataFrame) -> np.ndarray:
    model = pipeline.named_steps["model"]
    if hasattr(model, "predict_proba"):
        return pipeline.predict_proba(X)[:, 1]
    return pipeline.decision_function(X)


def _run_group_aware_screening(baseline: pd.DataFrame, enhanced: pd.DataFrame, out_dir: Path) -> None:
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("xgboost is required for V2.1 model screening. Install requirements.txt first.") from exc

    models_template = {
        "Gradient Boosting": lambda ratio: GradientBoostingClassifier(random_state=SEED),
        "XGBoost": lambda ratio: XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, scale_pos_weight=ratio,
            eval_metric="logloss", tree_method="hist", random_state=SEED,
            n_jobs=-1, verbosity=0,
        ),
        "Random Forest": lambda ratio: RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=-1,
        ),
        "Logistic Regression": lambda ratio: LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED,
        ),
        "Decision Tree": lambda ratio: DecisionTreeClassifier(
            min_samples_leaf=5, class_weight="balanced", random_state=SEED,
        ),
        "KNN": lambda ratio: KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1),
        "SVM": lambda ratio: SVC(kernel="rbf", C=1.0, class_weight="balanced"),
    }
    feature_sets = {
        "Baseline": (baseline, BASELINE_FEATURES),
        "Graph Enhanced": (enhanced, BASELINE_FEATURES + ADVANCED_GRAPH_FEATURES),
    }
    fold_rows, summary_rows, oof_frames = [], [], []

    for feature_set_name, (frame, features) in feature_sets.items():
        train = frame[frame["split"] == "train"].reset_index(drop=True).copy()
        X = train[features]
        y = train["is_fraud_ring"].astype(int)
        groups = train["group_id"]
        neg, pos = int((y == 0).sum()), int((y == 1).sum())
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = list(splitter.split(X, y, groups=groups))
        for fold_no, (tr_idx, va_idx) in enumerate(folds, start=1):
            if set(groups.iloc[tr_idx]).intersection(set(groups.iloc[va_idx])):
                raise ValueError(f"Group leakage in {feature_set_name} fold {fold_no}.")

        for model_name, factory in models_template.items():
            model = factory(neg / pos)
            oof = np.full(len(train), np.nan)
            fold_metrics = []
            start = time.time()
            for fold_no, (tr_idx, va_idx) in enumerate(folds, start=1):
                pipeline = _make_pipeline(features, clone(model))
                pipeline.fit(X.iloc[tr_idx], y.iloc[tr_idx])
                scores = _score_vector(pipeline, X.iloc[va_idx])
                oof[va_idx] = scores
                y_valid = y.iloc[va_idx]
                pr = average_precision_score(y_valid, scores)
                roc = roc_auc_score(y_valid, scores)
                ring_groups = train.iloc[va_idx].loc[y_valid.to_numpy() == 1, "group_id"].nunique()
                row = {
                    "Feature_Set": feature_set_name,
                    "Model": model_name,
                    "Fold": fold_no,
                    "Validation_Customers": len(va_idx),
                    "Validation_Ring_Members": int(y_valid.sum()),
                    "Validation_Ring_Groups": int(ring_groups),
                    "PR_AUC": pr,
                    "ROC_AUC": roc,
                }
                fold_rows.append(row)
                fold_metrics.append(row)
            if np.isnan(oof).any():
                raise ValueError(f"Missing OOF predictions for {feature_set_name} / {model_name}.")
            elapsed = time.time() - start
            fdf = pd.DataFrame(fold_metrics)
            summary_rows.append({
                "Feature_Set": feature_set_name,
                "Model": model_name,
                "Feature_Count": len(features),
                "Mean_PR_AUC": fdf["PR_AUC"].mean(),
                "Std_PR_AUC": fdf["PR_AUC"].std(),
                "Mean_ROC_AUC": fdf["ROC_AUC"].mean(),
                "Std_ROC_AUC": fdf["ROC_AUC"].std(),
                "Pooled_OOF_PR_AUC": average_precision_score(y, oof),
                "Pooled_OOF_ROC_AUC": roc_auc_score(y, oof),
                "Training_Time_Seconds": elapsed,
            })
            oof_frames.append(pd.DataFrame({
                "customer_id": train["customer_id"],
                "group_id": train["group_id"],
                "Feature_Set": feature_set_name,
                "Model": model_name,
                "Actual": y,
                "OOF_Score": oof,
            }))
            print(f"CV {feature_set_name} / {model_name}: mean PR-AUC={fdf['PR_AUC'].mean():.6f}")

    pd.DataFrame(fold_rows).to_csv(out_dir / "V2_1_group_aware_cv_fold_metrics.csv", index=False)
    summary = pd.DataFrame(summary_rows).sort_values(["Feature_Set", "Mean_PR_AUC"], ascending=[True, False])
    summary.to_csv(out_dir / "V2_1_group_aware_cv_summary.csv", index=False)
    pd.concat(oof_frames, ignore_index=True).to_csv(out_dir / "V2_1_group_aware_cv_oof_predictions.csv", index=False)


def _run_hyperparameter_tuning(
    baseline: pd.DataFrame, enhanced: pd.DataFrame,
    out_dir: Path, results_out_dir: Path,
) -> pd.DataFrame:
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise ImportError("xgboost is required for tree-model tuning. Install requirements.txt first.") from exc

    feature_sets = {
        "Baseline": (baseline, BASELINE_FEATURES),
        "Graph Enhanced": (enhanced, BASELINE_FEATURES + ADVANCED_GRAPH_FEATURES),
    }
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    categorical = ["nationality", "occupation"]

    # Logistic Regression grid from the original V2.1 tuning cell.
    logistic_grid = {"model__C": [0.001, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]}
    logistic_results = []
    for set_name, (frame, features) in feature_sets.items():
        train = frame[frame["split"] == "train"].reset_index(drop=True).copy()
        X, y, groups = train[features], train["is_fraud_ring"].astype(int), train["group_id"]
        estimator = LogisticRegression(class_weight="balanced", max_iter=4000, solver="lbfgs", random_state=SEED)
        search = GridSearchCV(
            _make_pipeline(features, estimator), logistic_grid,
            scoring="average_precision", cv=splitter, refit=True,
            n_jobs=-1, verbose=0, return_train_score=False, error_score="raise",
        )
        search.fit(X, y, groups=groups)
        frame_results = pd.DataFrame(search.cv_results_)
        frame_results["Feature_Set"] = set_name
        frame_results["Feature_Count"] = len(features)
        logistic_results.append(frame_results)
        print(f"Logistic tuning {set_name}: best={search.best_params_}, mean PR-AUC={search.best_score_:.6f}")
    logistic_all = pd.concat(logistic_results, ignore_index=True)
    logistic_all.to_csv(out_dir / "V2_1_group_aware_logistic_tuning_results.csv", index=False)

    # Gradient Boosting and XGBoost grids from the original V2.1 tree tuning cell.
    tree_grids = {
        "Gradient Boosting": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.03, 0.1],
            "model__max_depth": [2, 3],
            "model__min_samples_leaf": [5],
        },
        "XGBoost": {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.03, 0.05],
            "model__max_depth": [2, 3],
            "model__min_child_weight": [1, 5],
        },
    }
    tree_results = []
    for set_name, (frame, features) in feature_sets.items():
        train = frame[frame["split"] == "train"].reset_index(drop=True).copy()
        X, y, groups = train[features], train["is_fraud_ring"].astype(int), train["group_id"]
        neg, pos = int((y == 0).sum()), int((y == 1).sum())
        scale_pos_weight = neg / pos
        for model_name, grid in tree_grids.items():
            if model_name == "Gradient Boosting":
                estimator = GradientBoostingClassifier(random_state=SEED)
            else:
                estimator = XGBClassifier(
                    scale_pos_weight=scale_pos_weight,
                    subsample=0.8, colsample_bytree=0.8,
                    eval_metric="logloss", tree_method="hist",
                    random_state=SEED, n_jobs=1, verbosity=0,
                )
            search = GridSearchCV(
                _make_pipeline(features, estimator), grid,
                scoring="average_precision", cv=splitter,
                n_jobs=-1, refit=True, error_score="raise", verbose=0,
            )
            search.fit(X, y, groups=groups)
            frame_results = pd.DataFrame(search.cv_results_)
            frame_results["Feature_Set"] = set_name
            frame_results["Model"] = model_name
            frame_results["Feature_Count"] = len(features)
            tree_results.append(frame_results)
            print(f"Tree tuning {set_name} / {model_name}: best={search.best_params_}, mean PR-AUC={search.best_score_:.6f}")
    tree_all = pd.concat(tree_results, ignore_index=True)
    tree_all.to_csv(out_dir / "V2_1_group_aware_tree_model_tuning_results.csv", index=False)

    # Match the separate three-row pivot created for the presentation.
    # This artifact is distinct from V2_1_group_aware_cv_summary.csv.
    records = []
    for feature_set, score in logistic_all.groupby("Feature_Set")["mean_test_score"].max().items():
        records.append({
            "Model": "Logistic Regression",
            "Feature_Set": feature_set,
            "Best_Mean_5Fold_PR_AUC": float(score),
        })
    for (feature_set, model_name), score in tree_all.groupby(
        ["Feature_Set", "Model"]
    )["mean_test_score"].max().items():
        records.append({
            "Model": model_name,
            "Feature_Set": feature_set,
            "Best_Mean_5Fold_PR_AUC": float(score),
        })
    cv_comparison = pd.DataFrame(records)
    comparison = cv_comparison.pivot(
        index="Model", columns="Feature_Set", values="Best_Mean_5Fold_PR_AUC"
    ).reset_index()
    comparison.columns.name = None
    comparison["Change_Percent"] = (
        comparison["Graph Enhanced"] / comparison["Baseline"] - 1
    ) * 100
    results_out_dir.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(
        results_out_dir / "V2_1_tuned_five_fold_cv_comparison.csv", index=False
    )
    return comparison


def _evaluate(
    y: pd.Series, scores: np.ndarray, threshold: float,
    model_name: str, dataset_name: str, include_model: bool = True,
) -> dict:
    pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    result = {
        "Dataset": dataset_name,
        "Threshold": float(threshold),
        "PR_AUC": average_precision_score(y, scores),
        "ROC_AUC": roc_auc_score(y, scores),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "FPR": fp / (fp + tn) if (fp + tn) else 0.0,
        "Specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "Accuracy": accuracy_score(y, pred),
        "Balanced_Accuracy": balanced_accuracy_score(y, pred),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Customers_Flagged": int(pred.sum()),
        "Known_Ring_Members": int(y.sum()),
        "Total_Customers": int(len(y)),
    }
    if include_model:
        # The original GB metrics CSV omitted Model; its label was added only
        # when the final two-model comparison was assembled. LR retained Model.
        result = {"Model": model_name, **result}
    return result


def _select_max_f1_threshold(y: pd.Series, scores: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1_values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best_idx = int(np.argmax(f1_values))
    return float(thresholds[best_idx]), float(f1_values[best_idx])


def _run_validation_comparison(baseline: pd.DataFrame, enhanced: pd.DataFrame, out_dir: Path) -> None:
    candidates = {
        "Baseline Logistic Regression": (baseline, BASELINE_FEATURES, LogisticRegression(C=0.01, class_weight="balanced", max_iter=4000, solver="lbfgs", random_state=SEED)),
        "Graph Enhanced Logistic Regression": (enhanced, BASELINE_FEATURES + ADVANCED_GRAPH_FEATURES, LogisticRegression(C=100, class_weight="balanced", max_iter=4000, solver="lbfgs", random_state=SEED)),
        "Baseline Gradient Boosting": (baseline, BASELINE_FEATURES, GradientBoostingClassifier(n_estimators=100, learning_rate=0.03, max_depth=2, min_samples_leaf=5, random_state=SEED)),
        "Graph Enhanced Gradient Boosting": (enhanced, BASELINE_FEATURES + ADVANCED_GRAPH_FEATURES, GradientBoostingClassifier(n_estimators=100, learning_rate=0.03, max_depth=2, min_samples_leaf=5, random_state=SEED)),
    }
    metrics_rows, threshold_rows, prediction_frames = [], [], []
    for name, (frame, features, estimator) in candidates.items():
        train = frame[frame["split"] == "train"].copy()
        valid = frame[frame["split"] == "validation"].copy()
        pipe = _make_pipeline(features, estimator)
        pipe.fit(train[features], train["is_fraud_ring"].astype(int))
        scores = _score_vector(pipe, valid[features])
        y = valid["is_fraud_ring"].astype(int)
        thr, best_f1 = _select_max_f1_threshold(y, scores)
        row = {
            "Model": name, "Features": len(features),
            "Validation_PR_AUC": average_precision_score(y, scores),
            "Validation_ROC_AUC": roc_auc_score(y, scores),
        }
        for threshold, suffix in [(0.50, "0_5"), (thr, "Best_F1")]:
            result = _evaluate(y, scores, threshold, name, "Validation")
            row[f"Precision_{suffix}"] = result["Precision"]
            row[f"Recall_{suffix}"] = result["Recall"]
            row[f"F1_{suffix if suffix == '0_5' else 'Best'}"] = result["F1"]
            row[f"FPR_{suffix}"] = result["FPR"]
        row["Best_F1_Threshold"] = thr
        best_result = _evaluate(y, scores, thr, name, "Validation")
        for key in ["TN", "FP", "FN", "TP"]:
            row[f"{key}_Best_F1"] = best_result[key]
        metrics_rows.append(row)
        threshold_rows.append({
            "Model": name, "Threshold_0_5": 0.50,
            "Best_F1_Threshold": thr, "Best_F1": best_f1,
            "Best_Precision": best_result["Precision"],
            "Best_Recall": best_result["Recall"], "Best_FPR": best_result["FPR"],
        })
        prediction_frames.append(pd.DataFrame({
            "customer_id": valid["customer_id"], "group_id": valid["group_id"],
            "Actual": y, "Probability": scores, "Model": name,
        }))
    pd.DataFrame(metrics_rows).to_csv(out_dir / "V2_1_group_aware_validation_metrics.csv", index=False)
    pd.DataFrame(threshold_rows).to_csv(out_dir / "V2_1_group_aware_validation_thresholds.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(out_dir / "V2_1_group_aware_validation_predictions.csv", index=False)


def _run_selected_final_model(
    frame: pd.DataFrame, features: list[str], estimator, model_name: str,
    out_dir: Path, metrics_file: str, validation_file: str,
    test_file: str, model_file: str, include_model_field: bool = True,
) -> pd.DataFrame:
    train = frame[frame["split"] == "train"].copy()
    valid = frame[frame["split"] == "validation"].copy()
    test = frame[frame["split"] == "test"].copy()

    # Verify all split groups are disjoint before model fitting.
    groups = {name: set(part["group_id"]) for name, part in [("train", train), ("validation", valid), ("test", test)]}
    if groups["train"] & groups["validation"] or groups["train"] & groups["test"] or groups["validation"] & groups["test"]:
        raise ValueError("Group leakage detected between train, validation and test partitions.")

    pipeline = _make_pipeline(features, estimator)
    pipeline.fit(train[features], train["is_fraud_ring"].astype(int))
    y_valid = valid["is_fraud_ring"].astype(int)
    y_test = test["is_fraud_ring"].astype(int)
    valid_scores = _score_vector(pipeline, valid[features])
    test_scores = _score_vector(pipeline, test[features])
    threshold, best_f1 = _select_max_f1_threshold(y_valid, valid_scores)

    metric_rows = []
    for split_name, y, scores in [("Validation", y_valid, valid_scores), ("Test", y_test, test_scores)]:
        metric_rows.append(_evaluate(y, scores, threshold, model_name, split_name, include_model=include_model_field))
        metric_rows.append(_evaluate(y, scores, 0.50, model_name, split_name, include_model=include_model_field))
    pd.DataFrame(metric_rows).to_csv(out_dir / metrics_file, index=False)

    validation_predictions = pd.DataFrame({
        "customer_id": valid["customer_id"],
        "fraud_ring_id": valid["fraud_ring_id"],
        "Actual": y_valid,
        "Risk_Score": valid_scores,
        "Predicted": (valid_scores >= threshold).astype(int),
    })
    test_predictions = pd.DataFrame({
        "customer_id": test["customer_id"],
        "fraud_ring_id": test["fraud_ring_id"],
        "Actual": y_test,
        "Risk_Score": test_scores,
        "Predicted": (test_scores >= threshold).astype(int),
    })
    validation_predictions.to_csv(out_dir / validation_file, index=False)
    test_predictions.to_csv(out_dir / test_file, index=False)
    joblib.dump(pipeline, out_dir / model_file)
    print(f"{model_name}: validation-selected threshold={threshold:.9f}, validation F1={best_f1:.6f}")
    return pd.DataFrame(metric_rows)


def run_supervised(
    customers: pd.DataFrame,
    transactions: pd.DataFrame,
    rings: pd.DataFrame,
    graph_features: pd.DataFrame,
    split_out_dir: Path,
    model_out_dir: Path,
    results_out_dir: Path,
) -> dict:
    for folder in [split_out_dir, model_out_dir, results_out_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    assignments = _create_group_assignments(customers, rings)
    assignments.to_csv(split_out_dir / "V2_1_group_aware_split_assignments.csv", index=False)
    assignments.to_csv(model_out_dir / "V2_1_group_aware_split_assignments.csv", index=False)
    baseline, enhanced, _ = _build_modelling_datasets(customers, transactions, rings, graph_features, assignments, model_out_dir)

    # Split-distribution audit is stored separately from the raw assignment rows.
    split_summary = assignments.groupby("split").agg(
        customers=("customer_id", "count"), ring_members=("is_fraud_ring", "sum"), rings=("fraud_ring_id", "nunique")
    ).reset_index()
    split_summary.to_csv(split_out_dir / "V2_1_group_aware_split_summary.csv", index=False)

    print("Running 14-model, 5-fold StratifiedGroupKFold screening. This is the exploratory CV summary artifact.")
    _run_group_aware_screening(baseline, enhanced, model_out_dir)

    print("Running Logistic Regression and tree-model hyperparameter tuning.")
    tuned_comparison = _run_hyperparameter_tuning(
        baseline, enhanced, model_out_dir, results_out_dir
    )

    print("Running the four shortlisted-model validation comparison.")
    _run_validation_comparison(baseline, enhanced, model_out_dir)

    print("Running final selected graph-enhanced Gradient Boosting evaluation.")
    gb_metrics = _run_selected_final_model(
        enhanced, BASELINE_FEATURES + ADVANCED_GRAPH_FEATURES,
        GradientBoostingClassifier(n_estimators=100, learning_rate=0.03, max_depth=2, min_samples_leaf=5, random_state=SEED),
        "Graph Enhanced Gradient Boosting", model_out_dir,
        "V2_1_group_aware_final_validation_test_metrics.csv",
        "V2_1_group_aware_final_validation_predictions.csv",
        "V2_1_group_aware_final_test_predictions.csv",
        "V2_1_selected_graph_enhanced_gradient_boosting.joblib",
        include_model_field=False,
    )
    print("Running final selected graph-enhanced Logistic Regression evaluation.")
    lr_metrics = _run_selected_final_model(
        enhanced, BASELINE_FEATURES + ADVANCED_GRAPH_FEATURES,
        LogisticRegression(C=100, class_weight="balanced", max_iter=4000, solver="lbfgs", random_state=SEED),
        "Graph Enhanced Logistic Regression", model_out_dir,
        "V2_1_group_aware_logistic_validation_test_metrics.csv",
        "V2_1_group_aware_logistic_validation_predictions.csv",
        "V2_1_group_aware_logistic_test_predictions.csv",
        "V2_1_graph_enhanced_logistic_regression.joblib",
    )

    # Reviewer-facing comparison follows the existing results assembly: the GB
    # CSV has no Model column, so its label is appended at comparison time.
    gb_test = gb_metrics[gb_metrics["Dataset"] == "Test"].copy()
    gb_test["Model"] = "Graph Enhanced Gradient Boosting"
    lr_test = lr_metrics[lr_metrics["Dataset"] == "Test"].copy()
    test_comparison = pd.concat([gb_test, lr_test], ignore_index=True, sort=False)
    test_comparison.to_csv(results_out_dir / "V2_1_graph_enhanced_test_model_comparison.csv", index=False)
    final_metrics = pd.concat([gb_metrics, lr_metrics], ignore_index=True, sort=False)
    final_metrics.to_csv(results_out_dir / "V2_1_final_selected_models_validation_test_metrics.csv", index=False)

    # Replicate a human-readable README while keeping the two CV artifacts distinct.
    cv_summary = pd.read_csv(model_out_dir / "V2_1_group_aware_cv_summary.csv")
    readme_lines = [
        "307-MEMBER V2.1 REPRODUCIBLE PIPELINE RESULTS",
        "",
        "Dataset: 10,000 customers; 30,000 transactions; 307 known ring members; 50 fraud rings.",
        "Group-aware split: train 6,388 / 185 ring members / 32 rings; validation 1,596 / 43 / 6; test 2,016 / 79 / 12.",
        "",
        "TUNED FIVE-FOLD GROUP-AWARE CROSS-VALIDATION (HYPERPARAMETER SEARCH RESULTS)",
        "This table is saved separately as V2_1_tuned_five_fold_cv_comparison.csv.",
    ]
    for _, row in tuned_comparison.iterrows():
        readme_lines.append(
            f"{row['Model']}: Baseline {row['Baseline']:.6f}; "
            f"Graph Enhanced {row['Graph Enhanced']:.6f}; "
            f"change {row['Change_Percent']:+.1f}%"
        )
    readme_lines += [
        "",
        "SEPARATE 14-MODEL GROUP-AWARE CV SCREENING SUMMARY",
        "See V2_1_group_aware_cv_summary.csv. Mean_PR_AUC and Pooled_OOF_PR_AUC are distinct calculations.",
    ]
    for _, row in cv_summary.iterrows():
        readme_lines.append(f"{row['Feature_Set']} | {row['Model']}: mean fold PR-AUC={row['Mean_PR_AUC']:.6f}; pooled OOF PR-AUC={row['Pooled_OOF_PR_AUC']:.6f}")
    readme_lines += [
        "",
        "Validation thresholds are selected on validation data only. The held-out test partition is not used to tune them.",
        "The pipeline writes only inside its unique reproducible run folder and does not modify the existing project outputs.",
    ]
    (results_out_dir / "README_307_Member_Results.txt").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

    return {
        "split_summary": split_summary.to_dict(orient="records"),
        "tuned_cv_comparison": tuned_comparison.to_dict(orient="records"),
        "gb_test": gb_metrics[gb_metrics["Dataset"] == "Test"].to_dict(orient="records"),
        "lr_test": lr_metrics[lr_metrics["Dataset"] == "Test"].to_dict(orient="records"),
    }
