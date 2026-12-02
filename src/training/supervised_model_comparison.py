"""
Customer-level fraud ring detection - supervised model comparison
==================================================================
Target : is_fraud_ring (1/0) = customer is a member of a ring listed in fraud_rings.csv
         (NOT the transaction-level is_fraud flag)
Models : Logistic Regression, Decision Tree, Random Forest, XGBoost, ANN (MLP), SVM (optional)
Metrics: Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix (+ plots)

HOW TO USE
1. Place the project CSVs in data/generated.
2. Update the CONFIG block if source file or column names differ.
3. Install dependencies from requirements.txt.
4. Run: python src/training/supervised_model_comparison.py
"""
import os
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")

# ============================== CONFIG (edit me) ==============================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "generated"
RESULTS_DIR = PROJECT_ROOT / "results" / "model_comparison"

#PROJECT_ROOT = Path(__file__).resolve().parents[1]
#DATA_DIR = PROJECT_ROOT / "data" / "raw"
#OUT_DIR = PROJECT_ROOT / "results"

CUSTOMERS_FILE = "customers.csv"
TRANSACTIONS_FILE = "transactions.csv"      # set to None if there is no transaction file
RINGS_FILE = "fraud_rings.csv"

CUSTOMER_ID = "customer_id"                 # id column in customers.csv
RING_MEMBER_COL = "customer_id"             # column in fraud_rings.csv holding the member id(s)
RING_MEMBERS_IN_ONE_CELL = False            # True if each row lists many ids, e.g. "C1;C2;C3"

TXN_CUSTOMER_COL = "customer_id"            # sender / owner id in transactions.csv
TXN_COUNTERPARTY_COL = None                 # e.g. "receiver_id"; None if not available
TXN_AMOUNT_COL = "amount"

# Columns that must NOT be used as features (target leakage / identifiers).
# Add ring_id, ring_size, any ring-derived columns, and the transaction is_fraud flag here.
DROP_COLS = ["fraud_ring_id", "ring_id", "fraud_type", "is_fraud"]
# Safety net: any column whose name contains one of these words is also dropped automatically
# (ring membership / fraud labels must never be predictors). Set to [] to disable.
LEAK_NAME_PATTERNS = ["ring", "fraud"]

USE_SVM = False                             # SVM is optional (slow on large data)
SEED = 42
TEST_SIZE, VAL_SIZE = 0.20, 0.15            # of the full data
MAX_CATEGORIES = 20                         # categorical columns above this are dropped
# ==============================================================================

TARGET = "is_fraud_ring"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ----------------------------- 1. Load + label --------------------------------
def load_data():
    cust = pd.read_csv(os.path.join(DATA_DIR, CUSTOMERS_FILE))
    rings = pd.read_csv(os.path.join(DATA_DIR, RINGS_FILE))

    members = rings[RING_MEMBER_COL].dropna().astype(str)
    if RING_MEMBERS_IN_ONE_CELL:
        members = members.apply(lambda s: re.split(r"[,;|\s]+", s.strip("[]")))
        members = members.explode()
    members = members.str.strip().str.strip("'\"")
    member_ids = set(members[members != ""])

    cust[TARGET] = cust[CUSTOMER_ID].astype(str).isin(member_ids).astype(int)
    print(f"Customers: {len(cust):,} | ring members: {cust[TARGET].sum():,} "
          f"({cust[TARGET].mean():.2%})")
    if cust[TARGET].sum() == 0:
        raise ValueError("No customer matched fraud_rings.csv - check CUSTOMER_ID / "
                         "RING_MEMBER_COL / RING_MEMBERS_IN_ONE_CELL.")
    return cust


# ----------------------------- 2. Features ------------------------------------
def add_transaction_features(cust):
    if not TRANSACTIONS_FILE:
        return cust
    txn = pd.read_csv(os.path.join(DATA_DIR, TRANSACTIONS_FILE))
    g = txn.groupby(TXN_CUSTOMER_COL)
    agg = g[TXN_AMOUNT_COL].agg(txn_count="count", txn_sum="sum", txn_mean="mean",
                                txn_max="max", txn_std="std")
    if TXN_COUNTERPARTY_COL:
        agg["n_counterparties"] = g[TXN_COUNTERPARTY_COL].nunique()
        inc = txn.groupby(TXN_COUNTERPARTY_COL)[TXN_AMOUNT_COL].agg(
            in_count="count", in_sum="sum")
        agg = agg.join(inc, how="outer")
        agg["degree_total"] = agg["txn_count"].fillna(0) + agg["in_count"].fillna(0)
    agg.index = agg.index.astype(str)

    cust = cust.copy()
    cust["_key"] = cust[CUSTOMER_ID].astype(str)
    cust = cust.merge(agg, how="left", left_on="_key", right_index=True).drop(columns="_key")
    new_cols = list(agg.columns)
    cust[new_cols] = cust[new_cols].fillna(0)
    return cust


def build_xy(cust):
    drop = {CUSTOMER_ID, TARGET, *DROP_COLS}
    auto = [c for c in cust.columns
            if any(p in c.lower() for p in LEAK_NAME_PATTERNS) and c not in drop]
    if auto:
        print(f"Auto-dropped leakage-risk columns (name matches {LEAK_NAME_PATTERNS}): {auto}")
    X = cust.drop(columns=[c for c in drop.union(auto) if c in cust.columns])
    # drop high-cardinality text columns (names, addresses, free text) and constant columns
    for c in list(X.columns):
        is_text = not (pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]))
        if is_text and X[c].nunique() > MAX_CATEGORIES:
            X = X.drop(columns=c)
        elif X[c].nunique(dropna=False) <= 1:
            X = X.drop(columns=c)
    return X, cust[TARGET].values


def make_preprocessor(X):
    num = X.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore",
                                               sparse_output=False))]), cat),
    ])


# ----------------------------- 3. Models --------------------------------------
def get_models(X, y_train):
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    def pipe(clf):
        return Pipeline([("prep", make_preprocessor(X)), ("clf", clf)])

    models = {
        "Logistic Regression": pipe(LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED)),
        "Decision Tree": pipe(DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=10, class_weight="balanced", random_state=SEED)),
        "Random Forest": pipe(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED)),
        "ANN (MLP)": pipe(MLPClassifier(
            hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=500,
            random_state=SEED)),
    }
    if HAS_XGB:
        models["XGBoost"] = pipe(XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="aucpr",
            n_jobs=-1, random_state=SEED))
    else:
        print("xgboost not installed - skipping XGBoost (pip install xgboost)")
    if USE_SVM:
        models["SVM (RBF)"] = pipe(SVC(
            kernel="rbf", probability=True, class_weight="balanced", random_state=SEED))
    return models


# MLPClassifier has no class_weight, so oversample the minority class (training set only)
OVERSAMPLE = {"ANN (MLP)"}


def oversample(X, y, seed=SEED):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    pos_up = rng.choice(pos, size=len(neg), replace=True)
    idx = rng.permutation(np.concatenate([neg, pos_up]))
    return X.iloc[idx], y[idx]


# ----------------------------- 4. Evaluation ----------------------------------
def best_f1_threshold(y_true, p):
    prec, rec, thr = precision_recall_curve(y_true, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)]) if len(thr) else 0.5


def main():
    cust = add_transaction_features(load_data())
    X, y = build_xy(cust)
    print(f"Features used ({X.shape[1]}): {list(X.columns)}")

    # stratified train / validation / test split
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=VAL_SIZE / (1 - TEST_SIZE), stratify=y_tmp, random_state=SEED)
    print(f"Train {len(X_train):,} | Val {len(X_val):,} | Test {len(X_test):,}")

    # leakage sanity check: a single feature that separates the classes almost perfectly is suspicious
    for c in X_train.select_dtypes(include=[np.number]).columns:
        v = X_train[c].fillna(X_train[c].median())
        if v.nunique() > 1:
            auc = roc_auc_score(y_train, v)
            if auc > 0.98 or auc < 0.02:
                print(f"WARNING: '{c}' alone gives AUC={auc:.3f} - check it is not leaking the label")

    models = get_models(X, y_train)
    rows, probs, cms = [], {}, {}

    for name, model in models.items():
        print(f"Training {name} ...")
        Xtr, ytr = oversample(X_train, y_train) if name in OVERSAMPLE else (X_train, y_train)
        model.fit(Xtr, ytr)

        thr = best_f1_threshold(y_val, model.predict_proba(X_val)[:, 1])  # tuned on validation
        p_test = model.predict_proba(X_test)[:, 1]
        pred = (p_test >= thr).astype(int)

        probs[name] = p_test
        cms[name] = confusion_matrix(y_test, pred)
        rows.append({
            "Model": name,
            "Threshold": round(thr, 3),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, p_test),
            "PR-AUC": average_precision_score(y_test, p_test),
        })

    res = pd.DataFrame(rows).set_index("Model").round(4).sort_values("F1", ascending=False)
    print("\n=== Test-set results ===\n", res.to_string())
    res.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"))

    # ---------- plots ----------
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax[0].plot(fpr, tpr, label=f"{name} ({res.loc[name, 'ROC-AUC']:.3f})")
        pr, rc, _ = precision_recall_curve(y_test, p)
        ax[1].plot(rc, pr, label=f"{name} ({res.loc[name, 'PR-AUC']:.3f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(title="ROC curves", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(y_test.mean(), color="k", ls="--", lw=0.8)
    ax[1].set(title="Precision-Recall curves", xlabel="Recall", ylabel="Precision")
    for a in ax:
        a.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_pr_curves.png"), dpi=150)
    plt.close()

    n = len(cms)
    cols = min(3, n)
    rws = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(4.5 * cols, 4 * rws), squeeze=False)
    for a, (name, cm) in zip(axes.ravel(), cms.items()):
        ConfusionMatrixDisplay(cm, display_labels=["Not ring", "Ring"]).plot(
            ax=a, colorbar=False, values_format="d")
        a.set_title(name)
    for a in axes.ravel()[n:]:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrices.png"), dpi=150)
    plt.close()

    res[["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]].plot.bar(figsize=(11, 5))
    plt.title("Model comparison (test set)")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "metric_comparison.png"), dpi=150)
    plt.close()

    # feature importance for tree models
    for name in ["Random Forest", "XGBoost"]:
        if name in models:
            pipe = models[name]
            names = pipe.named_steps["prep"].get_feature_names_out()
            imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names)
            imp.nlargest(15).sort_values().plot.barh(figsize=(7, 5), title=f"{name} - top features")
            plt.tight_layout()
            plt.savefig(os.path.join(RESULTS_DIR, f"feature_importance_{name.replace(' ', '_').lower()}.png"),
                        dpi=150)
            plt.close()

    print(f"\nSaved tables and plots to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
