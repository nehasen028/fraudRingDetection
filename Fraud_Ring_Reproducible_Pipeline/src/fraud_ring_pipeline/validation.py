from __future__ import annotations

from pathlib import Path
import pandas as pd


def write_v21_validation_report(
    frames: dict[str, pd.DataFrame],
    split: pd.DataFrame,
    baseline: pd.DataFrame,
    enhanced: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    """Reproduce the 32-check V2.1 validation report format from the project audit."""
    customers = frames["customers.csv"]
    transactions = frames["transactions.csv"]
    fraud_rings = frames["fraud_rings.csv"]
    relationships = frames["customer_relationships.csv"]

    checks: list[dict[str, str]] = []

    def add_check(name: str, observed, expected, passed: bool) -> None:
        checks.append({
            "Check": name,
            "Observed": str(observed),
            "Expected": str(expected),
            "Status": "PASS" if bool(passed) else "FAIL",
        })

    customer_ids = set(customers["customer_id"].astype(str))
    ring_ids = set(fraud_rings["customer_id"].astype(str))

    add_check("Customer row count", len(customers), 10000, len(customers) == 10000)
    add_check("Unique customer IDs", customers["customer_id"].nunique(), 10000, customers["customer_id"].nunique() == 10000)
    add_check("Transaction row count", len(transactions), 30000, len(transactions) == 30000)
    add_check("Fraud ring member rows", len(fraud_rings), 307, len(fraud_rings) == 307)
    add_check("Unique fraud ring members", fraud_rings["customer_id"].nunique(), 307, fraud_rings["customer_id"].nunique() == 307)
    add_check("Unique fraud rings", fraud_rings["fraud_ring_id"].nunique(), 50, fraud_rings["fraud_ring_id"].nunique() == 50)
    add_check(
        "No duplicate ring membership",
        fraud_rings.duplicated(["fraud_ring_id", "customer_id"]).sum(),
        0,
        not fraud_rings.duplicated(["fraud_ring_id", "customer_id"]).any(),
    )
    add_check("All ring members exist in customers", len(ring_ids - customer_ids), 0, ring_ids.issubset(customer_ids))
    add_check("Relationship row count", len(relationships), 10000, len(relationships) == 10000)

    for name, df in [
        ("Baseline modelling dataset", baseline),
        ("Graph-enhanced modelling dataset", enhanced),
    ]:
        add_check(f"{name}: rows", len(df), 10000, len(df) == 10000)
        add_check(f"{name}: unique customers", df["customer_id"].nunique(), 10000, df["customer_id"].nunique() == 10000)
        add_check(f"{name}: positive ring labels", int(df["is_fraud_ring"].sum()), 307, int(df["is_fraud_ring"].sum()) == 307)
        actual_customers = set(df["customer_id"].astype(str))
        add_check(
            f"{name}: customer coverage",
            len(actual_customers ^ customer_ids),
            0,
            actual_customers == customer_ids,
        )

    add_check("Split assignment row count", len(split), 10000, len(split) == 10000)
    add_check("Split assignment unique customers", split["customer_id"].nunique(), 10000, split["customer_id"].nunique() == 10000)
    add_check("Split assignment ring labels", int(split["is_fraud_ring"].sum()), 307, int(split["is_fraud_ring"].sum()) == 307)

    expected_rows = {"train": 6388, "validation": 1596, "test": 2016}
    expected_members = {"train": 185, "validation": 43, "test": 79}
    expected_rings = {"train": 32, "validation": 6, "test": 12}
    split_rows = split["split"].value_counts().to_dict()
    split_members = split.groupby("split")["is_fraud_ring"].sum().to_dict()
    split_ring_counts = (
        split[split["is_fraud_ring"] == 1]
        .groupby("split")["fraud_ring_id"].nunique().to_dict()
    )
    for name in expected_rows:
        add_check(f"{name} split customer count", split_rows.get(name, 0), expected_rows[name], split_rows.get(name, 0) == expected_rows[name])
        add_check(f"{name} split ring members", split_members.get(name, 0), expected_members[name], split_members.get(name, 0) == expected_members[name])
        add_check(f"{name} split distinct rings", split_ring_counts.get(name, 0), expected_rings[name], split_ring_counts.get(name, 0) == expected_rings[name])

    ring_split_leakage = (
        split[split["is_fraud_ring"] == 1]
        .groupby("fraud_ring_id")["split"].nunique().max()
    )
    add_check("Fraud rings kept within a single split", ring_split_leakage, 1, ring_split_leakage == 1)

    expected_labels = split.set_index("customer_id")["is_fraud_ring"].sort_index()
    for name, df in [("Baseline", baseline), ("Graph enhanced", enhanced)]:
        actual_labels = df.set_index("customer_id")["is_fraud_ring"].sort_index()
        mismatch_count = int((actual_labels != expected_labels).sum())
        add_check(f"{name} labels match group-aware assignments", mismatch_count, 0, actual_labels.equals(expected_labels))

    report = pd.DataFrame(checks, columns=["Check", "Observed", "Expected", "Status"])
    out_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(out_dir / "V2_1_dataset_validation_summary.csv", index=False)

    readme = """307-MEMBER V2.1 DATA VALIDATION

This folder contains validation evidence for the 307-member V2.1 dataset.

Dataset:
- 10,000 customers
- 30,000 transactions
- 307 unique fraud ring members
- 50 fraud rings

Group-aware split:
- Train: 6,388 customers; 185 ring members; 32 rings
- Validation: 1,596 customers; 43 ring members; 6 rings
- Test: 2,016 customers; 79 ring members; 12 rings

The split keeps each fraud ring within a single partition. The validation summary records the checks performed and their outcomes.

Dataset version: V2_Revised_Dataset_V2_1
"""
    (out_dir / "README_Data_Validation.txt").write_text(readme.strip(), encoding="utf-8")

    if (report["Status"] != "PASS").any():
        failures = report.loc[report["Status"] != "PASS"].to_string(index=False)
        raise RuntimeError(f"V2.1 validation failures detected:\n{failures}")
    return report
