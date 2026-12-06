from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow both `python src/run_pipeline.py` and package invocation.
PROJECT_ROOT_DEFAULT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fraud_ring_pipeline.common import (
    build_input_manifest,
    create_run_directory,
    load_raw_data,
    package_versions,
    write_json,
)
from fraud_ring_pipeline.supervised import run_supervised
from fraud_ring_pipeline.unsupervised import run_unsupervised
from fraud_ring_pipeline.validation import write_v21_validation_report


RESULT_DUPLICATES = [
    "V2_1_group_aware_cv_fold_metrics.csv",
    "V2_1_group_aware_cv_oof_predictions.csv",
    "V2_1_group_aware_cv_summary.csv",
    "V2_1_group_aware_final_test_predictions.csv",
    "V2_1_group_aware_final_validation_predictions.csv",
    "V2_1_group_aware_final_validation_test_metrics.csv",
    "V2_1_group_aware_logistic_test_predictions.csv",
    "V2_1_group_aware_logistic_tuning_results.csv",
    "V2_1_group_aware_logistic_validation_predictions.csv",
    "V2_1_group_aware_logistic_validation_test_metrics.csv",
    "V2_1_group_aware_tree_model_tuning_results.csv",
    "V2_1_group_aware_validation_metrics.csv",
    "V2_1_group_aware_validation_predictions.csv",
    "V2_1_group_aware_validation_thresholds.csv",
]
GRAPH_RESULT_DUPLICATES = [
    "community_size_summary.csv",
    "fraud_ring_community_distribution.csv",
    "unweighted_community_ring_evaluation.csv",
]


def copy_verified(src: Path, dst: Path) -> None:
    if not src.is_file():
        raise FileNotFoundError(f"Required output was not generated: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    if src.read_bytes() != dst.read_bytes():
        raise RuntimeError(f"Output copy verification failed: {src.name}")


def build_inventory(folder: Path) -> list[dict[str, object]]:
    rows = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        rows.append({
            "relative_path": str(path.relative_to(folder)),
            "bytes": path.stat().st_size,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible V2.1 Fraud Ring Detection pipeline."
    )
    parser.add_argument(
        "--project-root", type=Path, default=PROJECT_ROOT_DEFAULT,
        help="Project folder containing 01_Datasets (default: repository root).",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=None,
        help="Optional path to the eight V2.1 raw CSV files. Defaults to PROJECT_ROOT/01_Datasets.",
    )
    parser.add_argument(
        "--run-dir", type=Path, default=None,
        help="Optional new output directory. It must not already exist.",
    )
    args = parser.parse_args()

    project_root = args.project_root.expanduser().resolve()
    data_dir = (args.data_dir or (project_root / "01_Datasets")).expanduser().resolve()

    print("=" * 78)
    print("V2.1 FRAUD RING DETECTION — REPRODUCIBLE PIPELINE")
    print("=" * 78)
    print("Project root:", project_root)
    print("Input datasets:", data_dir)
    print("Expected dataset: 10,000 customers | 30,000 transactions | 307 members | 50 rings")

    # Validate inputs before creating any run output.
    frames = load_raw_data(data_dir, strict_v21=True)
    input_manifest = build_input_manifest(data_dir)

    run_dir = create_run_directory(project_root, str(args.run_dir) if args.run_dir else None)
    graph_dir = run_dir / "03_Graph_Analysis"
    validation_dir = run_dir / "02_Data_Validation"
    model_dir = run_dir / "04_Supervised_Modelling"
    results_dir = run_dir / "05_Results_and_Documentation"

    manifest = {
        "pipeline_name": "Fraud Ring Detection V2.1 Reproducible Pipeline",
        "dataset_version": "V2_Revised_Dataset_V2_1",
        "run_started_utc": datetime.now(timezone.utc).isoformat(),
        "run_directory": str(run_dir),
        "project_root": str(project_root),
        "input_directory": str(data_dir),
        "random_seed": 42,
        "input_files": input_manifest,
        "package_versions_at_start": package_versions(),
        "prior_outputs_modified": False,
        "workflow": [
            "raw-data validation",
            "Graph A weighted/unweighted Louvain analysis",
            "Graph B merchant-sharing experiments",
            "behavioural profiles and nearest neighbours",
            "Graph C behavioural similarity comparisons",
            "customer-level graph feature engineering",
            "group-aware split regeneration",
            "14-model five-fold StratifiedGroupKFold screening",
            "logistic/tree hyperparameter tuning",
            "validation threshold comparisons",
            "final graph-enhanced Gradient Boosting and Logistic Regression evaluation",
        ],
    }
    write_json(run_dir / "run_manifest.json", manifest)

    print("\n[1/4] Running unsupervised graph analysis...")
    graph_features = run_unsupervised(data_dir, graph_dir)

    print("\n[2/4] Running supervised modelling...")
    supervised_summary = run_supervised(
        customers=frames["customers.csv"],
        transactions=frames["transactions.csv"],
        rings=frames["fraud_rings.csv"],
        graph_features=graph_features,
        split_out_dir=validation_dir,
        model_out_dir=model_dir,
        results_out_dir=results_dir,
    )

    print("\n[3/4] Rebuilding the V2.1 validation report...")
    split_assignments = model_dir / "V2_1_group_aware_split_assignments.csv"
    import pandas as pd
    split_frame = pd.read_csv(split_assignments)
    baseline_frame = pd.read_csv(model_dir / "V2_1_baseline_group_aware_dataset.csv")
    enhanced_frame = pd.read_csv(model_dir / "V2_1_graph_enhanced_group_aware_dataset.csv")
    validation_report = write_v21_validation_report(
        frames, split_frame, baseline_frame, enhanced_frame, validation_dir
    )

    print("\n[4/4] Copying reviewer-facing result files into 05_Results_and_Documentation...")
    for filename in RESULT_DUPLICATES:
        copy_verified(model_dir / filename, results_dir / filename)
    for filename in GRAPH_RESULT_DUPLICATES:
        copy_verified(graph_dir / filename, results_dir / filename)
    # The main model-comparison CSV and result README are created in results_dir by the supervised stage.

    manifest.update({
        "run_completed_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETED",
        "validation_checks_passed": int((validation_report["Status"] == "PASS").sum()),
        "validation_checks_total": len(validation_report),
        "supervised_summary": supervised_summary,
        "output_inventory": build_inventory(run_dir),
        "package_versions_at_completion": package_versions(),
    })
    write_json(run_dir / "run_manifest.json", manifest)

    print("\n" + "=" * 78)
    print("PIPELINE COMPLETED")
    print("=" * 78)
    print("New output folder:", run_dir)
    passed_checks = int((validation_report["Status"] == "PASS").sum())
    print("Validation:", f"{passed_checks} / {len(validation_report)} checks passed")
    print("Original 01_Datasets–06_Notebooks folders were not modified.")
    print("Next: run src/verify_reproducibility.py against your existing project root.")


if __name__ == "__main__":
    main()
