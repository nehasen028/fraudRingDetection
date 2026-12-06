from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SEED = 42
EXPECTED_COUNTS = {
    "customers.csv": 10_000,
    "customer_relationships.csv": 10_000,
    "devices.csv": 8_000,
    "fraud_rings.csv": 307,
    "ips.csv": 7_000,
    "merchants.csv": 500,
    "sims.csv": 10_000,
    "transactions.csv": 30_000,
}

BASELINE_FEATURES = [
    "age", "nationality", "occupation", "account_age_days",
    "transaction_count", "average_transaction_amount",
    "median_transaction_amount", "maximum_transaction_amount",
    "transaction_amount_std", "distinct_merchants", "has_transactions",
    "shared_device_other_customer_count", "shared_ip_other_customer_count",
    "shared_device_is_shared", "shared_ip_is_shared",
]

ADVANCED_GRAPH_FEATURES = [
    "customer_direct_connection_count",
    "customer_shared_identifier_connection_strength",
    "customer_inverse_frequency_weighted_degree",
    "community_size", "community_internal_edge_count",
    "community_density", "community_average_customer_degree",
    "community_max_customer_degree", "community_external_edge_count",
]

GRAPH_FEATURE_COLUMNS = [
    "customer_direct_connection_count",
    "customer_shared_identifier_connection_strength",
    "shared_device_other_customer_count",
    "shared_ip_other_customer_count",
    "shared_device_is_shared",
    "shared_ip_is_shared",
    "customer_inverse_frequency_weighted_degree",
    "community_id",
    "community_size",
    "community_internal_edge_count",
    "community_density",
    "community_average_customer_degree",
    "community_max_customer_degree",
    "community_external_edge_count",
]

REQUIRED_RAW_COLUMNS = {
    "customers.csv": {"customer_id", "age", "nationality", "occupation", "account_age_days"},
    "customer_relationships.csv": {"customer_id", "sim_id", "device_id", "ip_id"},
    "fraud_rings.csv": {"fraud_ring_id", "customer_id", "shared_device_id", "shared_ip_id"},
    "transactions.csv": {"transaction_id", "customer_id", "merchant_id", "amount", "is_fraud"},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_raw_data(data_dir: Path, strict_v21: bool = True) -> dict[str, pd.DataFrame]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")

    missing = [name for name in EXPECTED_COUNTS if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing V2.1 input CSV files: {missing}")

    frames: dict[str, pd.DataFrame] = {}
    for name in EXPECTED_COUNTS:
        frame = pd.read_csv(data_dir / name)
        frame.columns = [str(c).strip() for c in frame.columns]
        if name in REQUIRED_RAW_COLUMNS:
            required = REQUIRED_RAW_COLUMNS[name]
            absent = sorted(required - set(frame.columns))
            if absent:
                raise ValueError(f"{name} is missing required columns: {absent}")
        if strict_v21 and len(frame) != EXPECTED_COUNTS[name]:
            raise ValueError(
                f"Unexpected row count for {name}: {len(frame):,}; "
                f"expected {EXPECTED_COUNTS[name]:,}. This script is configured for V2.1."
            )
        frames[name] = frame

    customers = frames["customers.csv"]
    rings = frames["fraud_rings.csv"]
    if customers["customer_id"].astype(str).duplicated().any():
        raise ValueError("customers.csv contains duplicate customer_id values.")
    if rings["customer_id"].astype(str).duplicated().any():
        raise ValueError("fraud_rings.csv contains duplicate customer memberships.")
    if rings["fraud_ring_id"].nunique() != 50:
        raise ValueError(f"Expected 50 rings; found {rings['fraud_ring_id'].nunique()}.")
    if rings["customer_id"].astype(str).nunique() != 307:
        raise ValueError("Expected 307 unique ring members in V2.1.")
    customer_ids = set(customers["customer_id"].astype(str))
    ring_ids = set(rings["customer_id"].astype(str))
    if not ring_ids.issubset(customer_ids):
        raise ValueError("Some fraud-ring members are absent from customers.csv.")

    for key, frame in frames.items():
        for col in ("customer_id", "fraud_ring_id", "device_id", "ip_id", "sim_id", "merchant_id"):
            if col in frame.columns:
                frame[col] = frame[col].astype("string")
    return frames


def create_run_directory(project_root: Path, run_dir_arg: str | None = None) -> Path:
    project_root = project_root.expanduser().resolve()
    if run_dir_arg:
        run_dir = Path(run_dir_arg).expanduser().resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir = (project_root / "reproducible_runs" / f"run_{stamp}").resolve()

    protected = {
        "01_Datasets", "02_Data_Validation", "03_Graph_Analysis",
        "04_Supervised_Modelling", "05_Results_and_Documentation",
        "06_Notebooks", "src",
    }
    if run_dir == project_root:
        raise ValueError("The run directory cannot be the project root.")
    try:
        relative = run_dir.relative_to(project_root)
    except ValueError:
        relative = None
    if relative and relative.parts and relative.parts[0] in protected:
        raise ValueError(
            f"The run directory cannot be inside protected project folder '{relative.parts[0]}'. "
            "Use the default reproducible_runs location or a separate directory."
        )

    if run_dir.exists():
        raise FileExistsError(
            f"Run folder already exists: {run_dir}\n"
            "Nothing has been overwritten. Use a new --run-dir or run again later."
        )
    run_dir.mkdir(parents=True, exist_ok=False)
    for folder in ["02_Data_Validation", "03_Graph_Analysis", "04_Supervised_Modelling", "05_Results_and_Documentation"]:
        (run_dir / folder).mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def build_input_manifest(data_dir: Path) -> dict[str, Any]:
    items = {}
    for name in sorted(EXPECTED_COUNTS):
        path = data_dir / name
        items[name] = {
            "rows": int(sum(1 for _ in path.open("r", encoding="utf-8-sig")) - 1),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return items


def write_dataset_validation(frames: dict[str, pd.DataFrame], out_dir: Path) -> dict[str, Any]:
    customers = frames["customers.csv"]
    relationships = frames["customer_relationships.csv"]
    transactions = frames["transactions.csv"]
    rings = frames["fraud_rings.csv"]

    checks = [
        ("customers_unique_customer_id", customers["customer_id"].is_unique),
        ("relationships_one_row_per_customer", relationships["customer_id"].is_unique),
        ("307_unique_ring_members", rings["customer_id"].nunique() == 307),
        ("50_unique_fraud_rings", rings["fraud_ring_id"].nunique() == 50),
        ("all_ring_members_in_customer_master", set(rings["customer_id"]).issubset(set(customers["customer_id"]))),
        ("transaction_customers_in_customer_master", set(transactions["customer_id"].dropna()).issubset(set(customers["customer_id"]))),
        ("transaction_amount_numeric", pd.to_numeric(transactions["amount"], errors="coerce").notna().all()),
        ("no_duplicate_ring_memberships", not rings.duplicated(["fraud_ring_id", "customer_id"]).any()),
    ]
    summary = {
        "dataset_version": "V2_Revised_Dataset_V2_1",
        "customers": len(customers),
        "transactions": len(transactions),
        "unique_ring_members": int(rings["customer_id"].nunique()),
        "fraud_rings": int(rings["fraud_ring_id"].nunique()),
        "checks": [{"check": name, "status": "PASS" if bool(ok) else "FAIL"} for name, ok in checks],
        "all_passed": all(bool(ok) for _, ok in checks),
    }
    pd.DataFrame(summary["checks"]).to_csv(out_dir / "V2_1_dataset_validation_summary.csv", index=False)
    (out_dir / "README_Data_Validation.txt").write_text(
        "307-MEMBER V2.1 DATA VALIDATION\n\n"
        f"Customers: {summary['customers']:,}\nTransactions: {summary['transactions']:,}\n"
        f"Known ring members: {summary['unique_ring_members']:,}\nFraud rings: {summary['fraud_rings']:,}\n\n"
        + "\n".join(f"{x['check']}: {x['status']}" for x in summary["checks"])
        + "\n\nExisting project files are never modified by this pipeline.\n",
        encoding="utf-8",
    )
    if not summary["all_passed"]:
        raise ValueError("One or more V2.1 dataset validation checks failed.")
    return summary


def package_versions() -> dict[str, str]:
    import importlib.metadata
    wanted = ["pandas", "numpy", "networkx", "scikit-learn", "matplotlib", "seaborn", "scipy", "xgboost", "joblib"]
    result = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in wanted:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not-installed"
    return result


def safe_float_equal(left: pd.Series, right: pd.Series, rtol: float = 1e-8, atol: float = 1e-10) -> bool:
    a = pd.to_numeric(left, errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(right, errors="coerce").to_numpy(dtype=float)
    return bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))
