from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


CSV_ROOTS = [
    "02_Data_Validation",
    "03_Graph_Analysis",
    "04_Supervised_Modelling",
    "05_Results_and_Documentation",
]


def _same_value(a, b, rtol: float, atol: float) -> bool:
    if pd.isna(a) and pd.isna(b):
        return True
    try:
        fa, fb = float(a), float(b)
        return math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol)
    except (TypeError, ValueError):
        return str(a) == str(b)


def _canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    candidates = [
        ["customer_id"],
        ["customer_id", "Model"],
        ["Feature_Set", "Model", "Fold"],
        ["Feature_Set", "Algorithm"],
        ["customer_id_1", "customer_id_2"],
        ["source", "target"],
        ["fraud_ring_id"],
        ["community_id"],
        ["Check"],
    ]
    for keys in candidates:
        if all(k in df.columns for k in keys) and not df.duplicated(keys).any():
            return df.sort_values(keys, kind="mergesort").reset_index(drop=True)
    return df.reset_index(drop=True)


def compare_csv(reference: Path, generated: Path, rtol: float, atol: float) -> tuple[str, str]:
    try:
        left = pd.read_csv(reference)
        right = pd.read_csv(generated)
    except Exception as exc:
        return "ERROR", f"CSV read error: {exc}"
    if list(left.columns) != list(right.columns):
        return "DIFFERENT", f"Column mismatch. Reference={list(left.columns)}; generated={list(right.columns)}"
    # Runtime measurements are expected to differ between machines and runs.
    runtime_columns = {
        "Training_Time_Seconds", "mean_fit_time", "std_fit_time",
        "mean_score_time", "std_score_time",
    }
    ignored = [c for c in left.columns if c in runtime_columns]
    compare_columns = [c for c in left.columns if c not in runtime_columns]
    if left[compare_columns].shape != right[compare_columns].shape:
        return "DIFFERENT", f"Shape mismatch after excluding runtime-only columns. Reference={left.shape}; generated={right.shape}"
    left, right = _canonicalize(left[compare_columns]), _canonicalize(right[compare_columns])
    for col in left.columns:
        a, b = left[col], right[col]
        for idx, (va, vb) in enumerate(zip(a.tolist(), b.tolist())):
            if not _same_value(va, vb, rtol, atol):
                return "DIFFERENT", f"First mismatch in column '{col}', canonical row {idx}: reference={va!r}, generated={vb!r}"
    note = f"Same shape and values within rtol={rtol}, atol={atol}"
    if ignored:
        note += f"; ignored runtime-only fields: {', '.join(ignored)}"
    return "MATCH", note


def _normalise_graph_value(value):
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return str(value)


def compare_graphml(reference: Path, generated: Path, rtol: float, atol: float) -> tuple[str, str]:
    try:
        a = nx.read_graphml(reference)
        b = nx.read_graphml(generated)
    except Exception as exc:
        return "ERROR", f"GraphML read error: {exc}"
    if (a.is_directed(), a.is_multigraph()) != (b.is_directed(), b.is_multigraph()):
        return "DIFFERENT", "Graph directed/multigraph type differs"
    if set(a.nodes) != set(b.nodes):
        return "DIFFERENT", f"Node set differs ({a.number_of_nodes()} vs {b.number_of_nodes()})"
    for node in a.nodes:
        attrs_a, attrs_b = a.nodes[node], b.nodes[node]
        if set(attrs_a) != set(attrs_b):
            return "DIFFERENT", f"Node attributes differ for {node}"
        for key in attrs_a:
            va, vb = attrs_a[key], attrs_b[key]
            try:
                if not math.isclose(float(va), float(vb), rel_tol=rtol, abs_tol=atol):
                    return "DIFFERENT", f"Node {node} attribute '{key}' differs: {va!r} vs {vb!r}"
            except (TypeError, ValueError):
                if str(va) != str(vb):
                    return "DIFFERENT", f"Node {node} attribute '{key}' differs: {va!r} vs {vb!r}"
    edge_a = {frozenset((u, v)): d for u, v, d in a.edges(data=True)}
    edge_b = {frozenset((u, v)): d for u, v, d in b.edges(data=True)}
    if set(edge_a) != set(edge_b):
        return "DIFFERENT", f"Edge set differs ({a.number_of_edges()} vs {b.number_of_edges()})"
    for edge, attrs_a in edge_a.items():
        attrs_b = edge_b[edge]
        if set(attrs_a) != set(attrs_b):
            return "DIFFERENT", f"Edge attributes differ for {tuple(edge)}"
        for key in attrs_a:
            va, vb = attrs_a[key], attrs_b[key]
            try:
                if not math.isclose(float(va), float(vb), rel_tol=rtol, abs_tol=atol):
                    return "DIFFERENT", f"Edge {tuple(edge)} attribute '{key}' differs: {va!r} vs {vb!r}"
            except (TypeError, ValueError):
                if str(va) != str(vb):
                    return "DIFFERENT", f"Edge {tuple(edge)} attribute '{key}' differs: {va!r} vs {vb!r}"
    return "MATCH", f"Same {a.number_of_nodes()} nodes, {a.number_of_edges()} edges, and edge attributes"


def check_presentation_metrics(run_dir: Path, atol: float = 0.00005) -> list[dict[str, str]]:
    results = []
    tuned_path = run_dir / "05_Results_and_Documentation" / "V2_1_tuned_five_fold_cv_comparison.csv"
    if tuned_path.exists():
        tuned = pd.read_csv(tuned_path)
        expected = {
            ("Logistic Regression", "Baseline"): 0.128232,
            ("Logistic Regression", "Graph Enhanced"): 0.172984,
            ("Gradient Boosting", "Baseline"): 0.154285,
            ("Gradient Boosting", "Graph Enhanced"): 0.157884,
            ("XGBoost", "Baseline"): 0.128027,
            ("XGBoost", "Graph Enhanced"): 0.111012,
        }
        for (algorithm, feature_set), target in expected.items():
            row = tuned[tuned["Model"] == algorithm]
            actual = float(row[feature_set].iloc[0]) if not row.empty else float("nan")
            passed = bool(row.shape[0] == 1 and math.isclose(actual, target, abs_tol=atol, rel_tol=0))
            results.append({"Check": f"Tuned CV {feature_set} / {algorithm}", "Expected": f"{target:.6f}", "Actual": f"{actual:.6f}", "Status": "PASS" if passed else "REVIEW"})
    else:
        results.append({"Check": "Tuned CV comparison file exists", "Expected": "present", "Actual": "missing", "Status": "MISSING"})

    for file_name, model_name, expected_values in [
        (
            "V2_1_group_aware_final_validation_test_metrics.csv",
            "Graph Enhanced Gradient Boosting",
            {"Validation": {"PR_AUC": 0.294004, "ROC_AUC": 0.867286, "Threshold": 0.166587, "TP": 13, "FP": 17, "FN": 30, "TN": 1536},
             "Test": {"PR_AUC": 0.168133, "ROC_AUC": 0.827441, "Threshold": 0.166587, "TP": 5, "FP": 17, "FN": 74, "TN": 1920}},
        ),
        (
            "V2_1_group_aware_logistic_validation_test_metrics.csv",
            "Graph Enhanced Logistic Regression",
            {"Validation": {"PR_AUC": 0.189669, "ROC_AUC": 0.835652, "Threshold": 0.882996, "TP": 17, "FP": 29, "FN": 26, "TN": 1524},
             "Test": {"PR_AUC": 0.278213, "ROC_AUC": 0.833803, "Threshold": 0.882996, "TP": 16, "FP": 27, "FN": 63, "TN": 1910}},
        ),
    ]:
        path = run_dir / "04_Supervised_Modelling" / file_name
        if not path.exists():
            results.append({"Check": file_name, "Expected": "present", "Actual": "missing", "Status": "MISSING"})
            continue
        df = pd.read_csv(path)
        if "Model" in df.columns:
            df = df[df["Model"] == model_name]
        for split_name, metrics in expected_values.items():
            row = df[df["Dataset"] == split_name]
            # Select the chosen operating threshold row, not the separate 0.50 reference row.
            if not row.empty:
                row = row.iloc[(row["Threshold"] - metrics["Threshold"]).abs().argsort()[:1]]
            passed = len(row) == 1
            actuals = {}
            for key, target in metrics.items():
                if passed:
                    actual = float(row.iloc[0][key])
                    actuals[key] = actual
                    if isinstance(target, int):
                        passed = passed and int(round(actual)) == target
                    else:
                        passed = passed and math.isclose(actual, target, abs_tol=atol, rel_tol=0)
            results.append({
                "Check": f"Presentation {model_name} {split_name}",
                "Expected": str(metrics),
                "Actual": str(actuals) if actuals else "no matching row",
                "Status": "PASS" if passed else "REVIEW",
            })
    return results



def check_graph_presentation_metrics(run_dir: Path) -> list[dict[str, str]]:
    results = []
    summary_path = run_dir / "03_Graph_Analysis" / "graph_A_summary.csv"
    expected_summary = {
        "nodes": 10000,
        "edges": 13469,
        "connected_components": 1325,
        "largest_connected_component": 6827,
        "device_only_edges": 6190,
        "ip_only_edges": 6827,
        "both_device_and_ip_edges": 452,
        "isolated_customers": 661,
        "weighted_communities": 1405,
        "unweighted_communities": 1405,
        "weighted_modularity": 0.96629,
        "unweighted_modularity": 0.964889,
        "fraud_rings_fully_contained_in_unweighted_communities": 40,
        "fraud_rings_split_across_unweighted_communities": 10,
        "communities_with_known_ring_members": 41,
        "communities_with_multiple_known_rings": 16,
    }
    if not summary_path.exists():
        return [{"Check": "Graph A presentation summary exists", "Expected": "present", "Actual": "missing", "Status": "MISSING"}]
    summary = pd.read_csv(summary_path)
    row = summary.iloc[0] if len(summary) == 1 else None
    for column, expected in expected_summary.items():
        actual = row[column] if row is not None and column in summary.columns else float("nan")
        if isinstance(expected, float):
            passed = row is not None and column in summary.columns and math.isclose(
                float(actual), expected, rel_tol=0, abs_tol=0.00005
            )
        else:
            passed = row is not None and column in summary.columns and int(round(float(actual))) == expected
        results.append({
            "Check": f"Graph A {column}", "Expected": str(expected),
            "Actual": str(actual), "Status": "PASS" if passed else "REVIEW",
        })
    return results

def main() -> None:
    parser = argparse.ArgumentParser(description="Compare one new pipeline run with the retained V2.1 project outputs.")
    parser.add_argument("--reference-root", type=Path, required=True, help="Existing verified project folder containing 01_Datasets–06_Notebooks.")
    parser.add_argument("--run-dir", type=Path, required=True, help="New reproducible run directory created by run_pipeline.py.")
    parser.add_argument("--rtol", type=float, default=1e-8)
    parser.add_argument("--atol", type=float, default=1e-10)
    args = parser.parse_args()

    reference_root = args.reference_root.expanduser().resolve()
    run_dir = args.run_dir.expanduser().resolve()
    rows: list[dict[str, str]] = []

    for root_name in CSV_ROOTS:
        ref_root = reference_root / root_name
        gen_root = run_dir / root_name
        if not gen_root.exists():
            rows.append({"File": root_name, "Status": "MISSING_GENERATED_FOLDER", "Details": "Generated folder missing"})
            continue
        generated_files = {
            path.relative_to(gen_root): path
            for path in gen_root.rglob("*") if path.is_file()
        }
        reference_files = {}
        if ref_root.exists():
            reference_files = {
                path.relative_to(ref_root): path
                for path in ref_root.rglob("*") if path.is_file()
                # Historical random-split experiments are deliberately not rerun.
                if "Archive_Pre_GroupAware_RandomSplit_20261204_034948" not in path.parts
            }
        for rel, generated in sorted(generated_files.items()):
            reference = reference_files.get(rel)
            status, details = "NO_REFERENCE", "No same-relative-path file in prior V2.1 folder"
            if reference is not None:
                if generated.suffix.lower() == ".csv":
                    status, details = compare_csv(reference, generated, args.rtol, args.atol)
                elif generated.suffix.lower() == ".graphml":
                    status, details = compare_graphml(reference, generated, args.rtol, args.atol)
                elif generated.suffix.lower() in {".png", ".zip"}:
                    status, details = "PRESENT", "Generated artifact exists; binary identity is not used as the reproducibility test"
                elif generated.suffix.lower() == ".joblib":
                    status, details = "PRESENT", "Model artifact exists; compare prediction outputs and metrics rather than binary serialization"
                else:
                    status, details = "PRESENT", "Generated artifact exists"
            rows.append({"File": str(Path(root_name) / rel), "Status": status, "Details": details})
        for rel, reference in sorted(reference_files.items()):
            if rel not in generated_files:
                rows.append({
                    "File": str(Path(root_name) / rel),
                    "Status": "MISSING_GENERATED_FILE",
                    "Details": "A retained reference artifact was not regenerated in this run",
                })

    rows.extend(check_presentation_metrics(run_dir, atol=0.00005))
    rows.extend(check_graph_presentation_metrics(run_dir))
    report = pd.DataFrame(rows)
    report_path = run_dir / "05_Results_and_Documentation" / "reproducibility_comparison.csv"
    report.to_csv(report_path, index=False)

    counts = report["Status"].value_counts().to_dict()
    print("=" * 78)
    print("REPRODUCIBILITY COMPARISON SUMMARY")
    print("=" * 78)
    print(report["Status"].value_counts().to_string())
    print("\nReport saved:", report_path)
    print("\nImportant interpretation:")
    print("- MATCH means the regenerated CSV or GraphML matches the reference within tolerance.")
    print("- PRESENT means a generated binary artifact exists; byte-identical serialization is not required.")
    print("- NO_REFERENCE means no old file exists at the same path, not a failure.")
    print("- DIFFERENT / ERROR / REVIEW requires investigation before treating the run as reproduced.")
    failed = report["Status"].isin([
        "DIFFERENT", "ERROR", "REVIEW", "MISSING_GENERATED_FOLDER",
        "MISSING_GENERATED_FILE", "MISSING",
    ]).any()
    if failed:
        print("\nRESULT: REVIEW REQUIRED — do not publish the regenerated run as a verified reproduction yet.")
        raise SystemExit(2)
    print("\nRESULT: No comparison failures detected. Review file-level statuses and chart outputs before sign-off.")


if __name__ == "__main__":
    main()
