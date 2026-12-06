from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from fraud_ring_pipeline.common import create_run_directory
from fraud_ring_pipeline.supervised import _select_max_f1_threshold
from fraud_ring_pipeline.unsupervised import _build_graph_a, _create_graph_features


def test_graph_a_and_customer_features(tmp_path: Path):
    customers = pd.DataFrame({
        "customer_id": ["C1", "C2", "C3", "C4"]
    })
    relationships = pd.DataFrame({
        "customer_id": ["C1", "C2", "C3", "C4"],
        "device_id": ["D1", "D1", "D3", None],
        "ip_id": ["IP1", "IP1", "IP3", None],
    })

    graph = _build_graph_a(customers, relationships)
    assert graph.number_of_nodes() == 4
    assert graph.number_of_edges() == 1
    assert graph["C1"]["C2"]["shared_device_count"] == 1
    assert graph["C1"]["C2"]["shared_ip_count"] == 1
    assert graph["C1"]["C2"]["weight"] == 2

    assignments = pd.DataFrame({
        "customer_id": ["C1", "C2", "C3", "C4"],
        "community_id": [1, 1, 2, 3],
    })
    output = tmp_path / "graph_features.csv"
    features = _create_graph_features(graph, relationships, assignments, output)

    assert output.is_file()
    row1 = features.set_index("customer_id").loc["C1"]
    assert row1["customer_direct_connection_count"] == 1
    assert row1["customer_shared_identifier_connection_strength"] == 2
    assert row1["shared_device_other_customer_count"] == 1
    assert row1["shared_ip_other_customer_count"] == 1
    assert row1["customer_inverse_frequency_weighted_degree"] == 2
    assert row1["community_size"] == 2
    assert row1["community_internal_edge_count"] == 1
    assert np.isclose(row1["community_density"], 1.0)


def test_threshold_selection_is_validation_based():
    y = pd.Series([0, 0, 1, 1])
    scores = np.array([0.10, 0.40, 0.35, 0.80])
    threshold, f1 = _select_max_f1_threshold(y, scores)
    assert np.isclose(threshold, 0.35)
    assert np.isclose(f1, 0.8)


def test_run_folder_is_unique_and_protected(tmp_path: Path):
    project = tmp_path / "project"
    project.mkdir()
    run = create_run_directory(project)
    assert run.exists()
    assert run.parent.name == "reproducible_runs"
    with pytest.raises(FileExistsError):
        create_run_directory(project, str(run))
    protected = project / "03_Graph_Analysis" / "new_run"
    with pytest.raises(ValueError):
        create_run_directory(project, str(protected))


def test_csv_comparison_ignores_runtime_columns(tmp_path: Path):
    from verify_reproducibility import compare_csv

    reference = tmp_path / "reference.csv"
    generated = tmp_path / "generated.csv"
    pd.DataFrame({"customer_id": ["C1", "C2"], "score": [0.1, 0.2], "Training_Time_Seconds": [5.0, 6.0]}).to_csv(reference, index=False)
    pd.DataFrame({"customer_id": ["C2", "C1"], "score": [0.2, 0.1], "Training_Time_Seconds": [55.0, 66.0]}).to_csv(generated, index=False)
    status, details = compare_csv(reference, generated, rtol=1e-8, atol=1e-10)
    assert status == "MATCH"
    assert "runtime-only" in details


def test_graphml_comparison_checks_graph_structure(tmp_path: Path):
    from verify_reproducibility import compare_graphml

    reference = tmp_path / "reference.graphml"
    generated = tmp_path / "generated.graphml"
    graph = nx.Graph()
    graph.add_node("C1", label="one")
    graph.add_node("C2")
    graph.add_edge("C1", "C2", weight=2)
    nx.write_graphml(graph, reference)
    nx.write_graphml(graph, generated)
    status, _ = compare_graphml(reference, generated, rtol=1e-8, atol=1e-10)
    assert status == "MATCH"

    different = nx.Graph()
    different.add_nodes_from(["C1", "C2"])
    nx.write_graphml(different, generated)
    status, _ = compare_graphml(reference, generated, rtol=1e-8, atol=1e-10)
    assert status == "DIFFERENT"
