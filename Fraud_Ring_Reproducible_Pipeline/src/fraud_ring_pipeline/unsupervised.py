from __future__ import annotations

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler

from .common import SEED


def _save_edgelist(
    graph: nx.Graph,
    path: Path,
    column_order: list[str] | None = None,
) -> None:
    # Preserve NetworkX edge iteration order and, where specified,
    # reproduce the original V2.1 CSV column layout.
    edge_frame = nx.to_pandas_edgelist(graph)

    if column_order is not None:
        expected_columns = ["source", "target", *column_order]
        missing = [
            column for column in expected_columns
            if column not in edge_frame.columns
        ]
        if missing:
            raise ValueError(
                f"Cannot export {path.name}; missing edge columns: {missing}"
            )
        edge_frame = edge_frame[expected_columns]

    edge_frame.to_csv(path, index=False)


def _communities_to_frame(communities: list[set[str]], start: int = 1) -> pd.DataFrame:
    records = []
    for community_id, members in enumerate(communities, start=start):
        for customer_id in sorted(members):
            records.append({"customer_id": str(customer_id), "community_id": community_id})
    return pd.DataFrame(records)


def _build_graph_a(customers: pd.DataFrame, relationships: pd.DataFrame) -> nx.Graph:
    graph = nx.Graph()
    customer_ids = customers["customer_id"].astype(str).tolist()
    graph.add_nodes_from(customer_ids)
    edge_data: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"shared_device_count": 0, "shared_ip_count": 0}
    )
    id_columns = {"device_id": "shared_device_count", "ip_id": "shared_ip_count"}

    rel = relationships.copy()
    rel["customer_id"] = rel["customer_id"].astype(str)
    for id_col, edge_attr in id_columns.items():
        valid = rel.dropna(subset=[id_col])
        for _, group in valid.groupby(id_col, sort=True):
            members = sorted(group["customer_id"].dropna().unique().tolist())
            for customer_a, customer_b in combinations(members, 2):
                edge_data[(customer_a, customer_b)][edge_attr] += 1

    # Keep insertion order from the notebook's identifier-group iteration.
    # Louvain can be sensitive to graph construction order even with a fixed seed.
    for (customer_a, customer_b), attrs in edge_data.items():
        device_count = int(attrs["shared_device_count"])
        ip_count = int(attrs["shared_ip_count"])
        graph.add_edge(
            customer_a,
            customer_b,
            shared_device_count=device_count,
            shared_ip_count=ip_count,
            weight=device_count + ip_count,
        )
    return graph


def _community_outputs(
    graph: nx.Graph,
    communities: list[set[str]],
    fraud_rings: pd.DataFrame,
    out_dir: Path,
    weighted: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    assignments = _communities_to_frame(communities, start=1)
    if weighted:
        assignments.to_csv(out_dir / "customer_community_assignments.csv", index=False)
        sizes = assignments.groupby("community_id").size().reset_index(name="community_size")
        sizes.to_csv(out_dir / "community_size_summary.csv", index=False)
    else:
        assignments.to_csv(out_dir / "customer_community_assignments_unweighted.csv", index=False)

    ring_lookup = fraud_rings[["customer_id", "fraud_ring_id"]].drop_duplicates().copy()
    ring_lookup["customer_id"] = ring_lookup["customer_id"].astype(str)
    evaluation = assignments.merge(ring_lookup, on="customer_id", how="left")
    evaluation["is_fraud_ring"] = evaluation["fraud_ring_id"].notna().astype(int)
    community_eval = evaluation.groupby("community_id").agg(
        community_size=("customer_id", "count"),
        ring_members=("is_fraud_ring", "sum"),
        distinct_fraud_rings=("fraud_ring_id", "nunique"),
    ).reset_index()
    community_eval["ring_member_percentage"] = (
        community_eval["ring_members"] / community_eval["community_size"] * 100
    )
    ring_distribution = (
        evaluation[evaluation["is_fraud_ring"] == 1]
        .groupby("fraud_ring_id")
        .agg(
            ring_members=("customer_id", "nunique"),
            communities_spanned=("community_id", "nunique"),
        )
        .reset_index()
    )
    ring_distribution["fully_in_one_community"] = ring_distribution["communities_spanned"] == 1
    if not weighted:
        community_eval.to_csv(out_dir / "unweighted_community_ring_evaluation.csv", index=False)
        ring_distribution.to_csv(out_dir / "fraud_ring_community_distribution.csv", index=False)
    return assignments, community_eval, ring_distribution


def _create_graph_features(
    graph: nx.Graph,
    relationships: pd.DataFrame,
    assignments: pd.DataFrame,
    out_path: Path,
) -> pd.DataFrame:
    customer_features = pd.DataFrame({"customer_id": list(graph.nodes())})
    degree = dict(graph.degree())
    weighted_degree = dict(graph.degree(weight="weight"))
    customer_features["customer_direct_connection_count"] = customer_features["customer_id"].map(degree)
    customer_features["customer_shared_identifier_connection_strength"] = customer_features["customer_id"].map(weighted_degree)

    rel = relationships.copy()
    rel["customer_id"] = rel["customer_id"].astype(str)
    inverse_frequency: dict[str, float] = defaultdict(float)
    for col, feature_name in [
        ("device_id", "shared_device_other_customer_count"),
        ("ip_id", "shared_ip_other_customer_count"),
    ]:
        counts = rel.groupby(col)["customer_id"].nunique()
        piece = rel[["customer_id", col]].copy()
        piece[feature_name] = (piece[col].map(counts).fillna(0) - 1).clip(lower=0)
        customer_features = customer_features.merge(
            piece[["customer_id", feature_name]], on="customer_id", how="left", validate="one_to_one"
        )
        for _, row in rel[["customer_id", col]].iterrows():
            ident = row[col]
            if pd.isna(ident):
                continue
            other_customers = int(counts.loc[ident]) - 1
            if other_customers > 0:
                inverse_frequency[str(row["customer_id"])] += 1.0 / other_customers

    customer_features["shared_device_is_shared"] = (
        customer_features["shared_device_other_customer_count"] > 0
    ).astype(int)
    customer_features["shared_ip_is_shared"] = (
        customer_features["shared_ip_other_customer_count"] > 0
    ).astype(int)
    customer_features["customer_inverse_frequency_weighted_degree"] = (
        customer_features["customer_id"].map(inverse_frequency).fillna(0.0)
    )
    customer_features = customer_features.merge(
        assignments, on="customer_id", how="left", validate="one_to_one"
    )

    community_of = dict(zip(assignments["customer_id"], assignments["community_id"]))
    community_records = []
    for community_id, group in assignments.groupby("community_id", sort=True):
        members = set(group["customer_id"].astype(str))
        subgraph = graph.subgraph(members)
        internal_degrees = dict(subgraph.degree())
        external_edges = sum(
            1 for u, v in graph.edges()
            if (u in members) != (v in members)
        )
        community_records.append({
            "community_id": community_id,
            "community_size": len(members),
            "community_internal_edge_count": subgraph.number_of_edges(),
            "community_density": nx.density(subgraph),
            "community_average_customer_degree": float(np.mean(list(internal_degrees.values()))) if internal_degrees else 0.0,
            "community_max_customer_degree": max(internal_degrees.values(), default=0),
            "community_external_edge_count": external_edges,
        })
    community_features = pd.DataFrame(community_records)
    customer_features = customer_features.merge(
        community_features, on="community_id", how="left", validate="many_to_one"
    )
    customer_features.to_csv(out_path, index=False)
    return customer_features


def _build_merchant_graphs(
    graph_a: nx.Graph, transactions: pd.DataFrame, customers: pd.DataFrame,
    fraud_rings: pd.DataFrame, graph_root: Path
) -> None:
    output = graph_root / "Graph_B_Expanded"
    output.mkdir(parents=True, exist_ok=True)
    cm = transactions[["customer_id", "merchant_id"]].drop_duplicates().dropna()
    cm["customer_id"] = cm["customer_id"].astype(str)
    merchant_to_customers = cm.groupby("merchant_id")["customer_id"].apply(lambda s: sorted(set(s)))
    pair_overlap: Counter = Counter()
    for customer_list in merchant_to_customers:
        for pair in combinations(customer_list, 2):
            pair_overlap[pair] += 1

    partition_a = nx.community.louvain_communities(graph_a, weight=None, resolution=1, seed=SEED)
    label_a = {node: cid for cid, community in enumerate(partition_a) for node in community}
    comparison_rows = []
    comparison_rows.append(_evaluate_variant_graph(graph_a, "Graph A - Device and IP", label_a, partition_a, graph_a, fraud_rings)[0])

    for threshold in [2, 3]:
        graph_b = graph_a.copy()
        # Preserve pair-discovery order from the source notebook.
        for (customer_1, customer_2), shared_count in pair_overlap.items():
            if shared_count >= threshold:
                if graph_b.has_edge(customer_1, customer_2):
                    graph_b[customer_1][customer_2]["shared_merchant_count"] = int(shared_count)
                else:
                    graph_b.add_edge(
                        customer_1, customer_2,
                        shared_merchant_count=int(shared_count), weight=1
                    )
        graph_name = f"Graph B{threshold}"
        result, communities = _evaluate_variant_graph(
            graph_b, graph_name, label_a, partition_a, graph_a, fraud_rings
        )
        comparison_rows.append(result)
        nx.write_graphml(graph_b, output / f"customer_graph_B{threshold}.graphml")
        _save_edgelist(
            graph_b,
            output / f"customer_graph_B{threshold}_edges.csv",
            column_order=[
                "weight",
                "shared_merchant_count",
                "shared_ip_count",
                "shared_device_count",
            ],
        )

    pd.DataFrame(comparison_rows).to_csv(output / "graph_A_vs_B_comparison.csv", index=False)

    customer_rings = fraud_rings.groupby("customer_id")["fraud_ring_id"].apply(set).to_dict()
    audit = []
    for (c1, c2), count in pair_overlap.items():
        if count < 3:
            continue
        rings_1, rings_2 = customer_rings.get(c1, set()), customer_rings.get(c2, set())
        if rings_1 and rings_2:
            rel = "Same known fraud ring" if rings_1.intersection(rings_2) else "Different known fraud rings"
        elif rings_1 or rings_2:
            rel = "One ring member and one non-ring customer"
        else:
            rel = "Both non-ring customers"
        audit.append({"customer_1": c1, "customer_2": c2, "shared_merchants": count, "relationship_type": rel})
    pd.DataFrame(audit, columns=["customer_1", "customer_2", "shared_merchants", "relationship_type"]).to_csv(
        output / "B3_merchant_edge_audit.csv", index=False
    )


def _evaluate_variant_graph(
    graph: nx.Graph, graph_name: str, partition_a_labels: dict[str, int],
    partition_a: list[set[str]], graph_a: nx.Graph, fraud_rings: pd.DataFrame
) -> tuple[dict, list[set[str]]]:
    communities = nx.community.louvain_communities(graph, weight=None, resolution=1, seed=SEED)
    mapping = {node: idx for idx, community in enumerate(communities) for node in community}
    node_order = sorted(graph_a.nodes())
    labels_a = [partition_a_labels[node] for node in node_order]
    labels_new = [mapping[node] for node in node_order]
    ari = adjusted_rand_score(labels_a, labels_new)
    ring_spans = []
    for _, group in fraud_rings.groupby("fraud_ring_id"):
        ring_spans.append(len({mapping[c] for c in group["customer_id"].astype(str) if c in mapping}))
    community_rings: dict[int, set[str]] = defaultdict(set)
    for _, row in fraud_rings.iterrows():
        cid = str(row["customer_id"])
        if cid in mapping:
            community_rings[mapping[cid]].add(str(row["fraud_ring_id"]))
    sizes = [len(c) for c in communities]
    result = {
        "Graph": graph_name,
        "Nodes": graph.number_of_nodes(),
        "Edges": graph.number_of_edges(),
        "Connected_components": nx.number_connected_components(graph),
        "Communities": len(communities),
        "Largest_community": max(sizes, default=0),
        "Average_community_size": round(float(np.mean(sizes)), 2) if sizes else 0,
        "Modularity": round(nx.community.modularity(graph, communities, weight=None), 6),
        "ARI_vs_Graph_A": round(float(ari), 6),
        "Rings_fully_contained": sum(x == 1 for x in ring_spans),
        "Rings_split": sum(x > 1 for x in ring_spans),
        "Communities_with_multiple_known_rings": sum(len(x) > 1 for x in community_rings.values()),
    }
    return result, communities


def _behaviour_analysis(customers: pd.DataFrame, transactions: pd.DataFrame, graph_root: Path) -> pd.DataFrame:
    behaviour_dir = graph_root / "Graph_C_Behaviour"
    behaviour_dir.mkdir(parents=True, exist_ok=True)
    tx = transactions.copy()
    profiles = tx.groupby("customer_id").agg(
        transaction_count=("transaction_id", "nunique"),
        average_transaction_amount=("amount", "mean"),
        median_transaction_amount=("amount", "median"),
        maximum_transaction_amount=("amount", "max"),
        transaction_amount_std=("amount", "std"),
        distinct_merchants=("merchant_id", "nunique"),
    ).reset_index()
    profiles = customers[["customer_id"]].merge(profiles, on="customer_id", how="left")
    profiles["has_transactions"] = profiles["transaction_count"].notna().astype(int)
    profiles.to_csv(behaviour_dir / "customer_transaction_behaviour_profiles.csv", index=False)

    behaviour = profiles[profiles["has_transactions"] == 1].copy()
    features = [
        "transaction_count", "average_transaction_amount", "median_transaction_amount",
        "maximum_transaction_amount", "transaction_amount_std", "distinct_merchants",
    ]
    X = behaviour[features].copy()
    X["transaction_amount_std"] = X["transaction_amount_std"].fillna(X["transaction_amount_std"].median())
    for column in ["average_transaction_amount", "median_transaction_amount", "maximum_transaction_amount", "transaction_amount_std"]:
        X[column] = np.log1p(X[column])
    scaled = RobustScaler().fit_transform(X)
    k = 6
    if len(behaviour) < k:
        raise ValueError(f"Need at least {k} customers with transactions for nearest-neighbour analysis.")
    nearest = NearestNeighbors(n_neighbors=k, metric="euclidean", algorithm="auto", n_jobs=-1)
    nearest.fit(scaled)
    distances, indices = nearest.kneighbors(scaled)
    neighbour_distances = distances[:, 1:]
    neighbour_indices = indices[:, 1:]
    ids = behaviour["customer_id"].astype(str).tolist()
    records = []
    for i, customer_id in enumerate(ids):
        for j in range(5):
            records.append({
                "customer_id": customer_id,
                "neighbour_customer_id": ids[int(neighbour_indices[i, j])],
                "distance": float(neighbour_distances[i, j]),
            })
    neighbours = pd.DataFrame(records)
    neighbours.to_csv(behaviour_dir / "behaviour_nearest_neighbours.csv", index=False)
    return neighbours


def _build_graph_c(
    graph_a: nx.Graph, customers: pd.DataFrame, fraud_rings: pd.DataFrame,
    neighbours: pd.DataFrame, graph_root: Path
) -> None:
    output = graph_root / "Graph_C_Comparison"
    output.mkdir(parents=True, exist_ok=True)
    nodes = customers["customer_id"].astype(str).tolist()
    graph_a = nx.relabel_nodes(graph_a, lambda x: str(x), copy=True)
    graph_a.add_nodes_from(nodes)
    baseline_partition = nx.community.louvain_communities(graph_a, weight=None, resolution=1, seed=SEED)
    base_mapping = {node: idx for idx, comm in enumerate(baseline_partition) for node in comm}

    def evaluate_and_save(graph: nx.Graph, graph_name: str) -> dict:
        communities = nx.community.louvain_communities(graph, weight=None, resolution=1, seed=SEED)
        mapping = {node: idx for idx, comm in enumerate(communities) for node in comm}
        node_order = sorted(graph_a.nodes())
        ari = adjusted_rand_score([base_mapping[n] for n in node_order], [mapping[n] for n in node_order])
        spans = []
        for _, group in fraud_rings.groupby("fraud_ring_id"):
            spans.append(len({mapping[str(c)] for c in group["customer_id"] if str(c) in mapping}))
        ring_by_community: dict[int, set[str]] = defaultdict(set)
        for _, row in fraud_rings.iterrows():
            cid = str(row["customer_id"])
            if cid in mapping:
                ring_by_community[mapping[cid]].add(str(row["fraud_ring_id"]))
        sizes = [len(c) for c in communities]
        result = {
            "Graph": graph_name,
            "Nodes": graph.number_of_nodes(),
            "Edges": graph.number_of_edges(),
            "Connected_components": nx.number_connected_components(graph),
            "Communities": len(communities),
            "Largest_community": max(sizes, default=0),
            "Average_community_size": round(float(np.mean(sizes)), 2) if sizes else 0,
            "Modularity": round(nx.community.modularity(graph, communities, weight=None), 6),
            "ARI_vs_Graph_A": round(float(ari), 6),
            "Rings_fully_contained": sum(x == 1 for x in spans),
            "Rings_split": sum(x > 1 for x in spans),
            "Communities_with_multiple_known_rings": sum(len(v) > 1 for v in ring_by_community.values()),
        }
        safe_name = graph_name.replace(" ", "_").replace("+", "plus")
        pd.DataFrame({"customer_id": list(mapping.keys()), "community_id": list(mapping.values())}).to_csv(
            output / f"{safe_name}_communities.csv", index=False
        )
        return result

    results = []
    results.append(evaluate_and_save(graph_a, "Graph A - Device and IP"))
    nx.write_graphml(graph_a, output / "Graph_A_original.graphml")

    for threshold in [0.0562, 0.1044, 0.1559]:
        selected = neighbours[neighbours["distance"] <= threshold]
        edge_data: dict[tuple[str, str], float] = {}
        for _, row in selected.iterrows():
            c1, c2 = str(row["customer_id"]), str(row["neighbour_customer_id"])
            if c1 == c2:
                continue
            pair = tuple(sorted((c1, c2)))
            d = float(row["distance"])
            if pair not in edge_data or d < edge_data[pair]:
                edge_data[pair] = d
        behaviour_graph = nx.Graph()
        behaviour_graph.add_nodes_from(nodes)
        # Preserve the order in which neighbour pairs first appeared.
        for (c1, c2), distance in edge_data.items():
            behaviour_graph.add_edge(c1, c2, relationship="behaviour_similarity", distance=distance)

        behaviour_name = f"Behaviour_Only_{threshold}"
        results.append(evaluate_and_save(behaviour_graph, behaviour_name))
        nx.write_graphml(behaviour_graph, output / f"{behaviour_name}.graphml")

        combined = graph_a.copy()
        for u, v, attrs in behaviour_graph.edges(data=True):
            if combined.has_edge(u, v):
                combined[u][v]["shared_behaviour_similarity"] = True
                combined[u][v]["behaviour_distance"] = attrs["distance"]
            else:
                combined.add_edge(u, v, shared_behaviour_similarity=True, behaviour_distance=attrs["distance"])
        graph_name = f"Graph C - Threshold {threshold}"
        results.append(evaluate_and_save(combined, graph_name))
        nx.write_graphml(combined, output / f"Graph_C_{threshold}.graphml")
        _save_edgelist(
            combined,
            output / f"Graph_C_{threshold}_edges.csv",
            column_order=[
                "shared_device_count",
                "behaviour_distance",
                "shared_behaviour_similarity",
                "weight",
                "shared_ip_count",
            ],
        )

    pd.DataFrame(results).to_csv(output / "Graph_A_vs_Graph_C_Comparison.csv", index=False)


def _create_charts(
    graph: nx.Graph, weighted_assign: pd.DataFrame, unweighted_assign: pd.DataFrame,
    fraud_rings: pd.DataFrame, graph_root: Path
) -> None:
    chart_dir = graph_root / "Charts"
    updated_dir = graph_root / "Charts_Updated"
    final_dir = graph_root / "Charts_Updated_Final"
    for folder in [chart_dir, updated_dir, final_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    ring_lookup = fraud_rings.groupby("customer_id")["fraud_ring_id"].first().to_dict()
    eval_df = unweighted_assign.copy()
    eval_df["fraud_ring_id"] = eval_df["customer_id"].map(ring_lookup)
    community_summary = eval_df.groupby("community_id").agg(
        ring_members=("fraud_ring_id", "count"), distinct_rings=("fraud_ring_id", "nunique"), community_size=("customer_id", "count")
    ).reset_index()
    selected_community = community_summary.sort_values(
        ["ring_members", "distinct_rings", "community_size"], ascending=False
    ).iloc[0]["community_id"]
    selected = set(unweighted_assign.loc[unweighted_assign["community_id"] == selected_community, "customer_id"])

    # Original network chart
    subgraph = graph.subgraph(selected).copy()
    ring_nodes = [n for n in subgraph if n in ring_lookup]
    non_ring_nodes = [n for n in subgraph if n not in ring_lookup]
    pos = nx.spring_layout(subgraph, seed=SEED, weight="weight", k=0.35, iterations=100)
    plt.figure(figsize=(14, 10))
    nx.draw_networkx_edges(subgraph, pos, alpha=0.25, width=0.8)
    nx.draw_networkx_nodes(subgraph, pos, nodelist=non_ring_nodes, node_color="lightgrey", node_size=35, label="Non-ring customer")
    nx.draw_networkx_nodes(subgraph, pos, nodelist=ring_nodes, node_color="crimson", node_size=85, label="Known fraud-ring member")
    nx.draw_networkx_labels(subgraph, pos, labels={n: n for n in ring_nodes}, font_size=7)
    plt.title(f"Customer Network - Community {selected_community}\nKnown ring members: {len(ring_nodes)} | Total customers: {len(subgraph)}")
    plt.legend(); plt.axis("off"); plt.tight_layout()
    plt.savefig(chart_dir / "01_fraud_ring_network.png", dpi=300, bbox_inches="tight"); plt.close()

    # Original community-size distribution
    w_sizes = weighted_assign.groupby("community_id").size().values
    u_sizes = unweighted_assign.groupby("community_id").size().values
    bins = np.logspace(0, np.log10(max(w_sizes.max(), u_sizes.max()) + 1), 25)
    plt.figure(figsize=(11, 7))
    plt.hist(u_sizes, bins=bins, alpha=0.6, label="Unweighted Louvain")
    plt.hist(w_sizes, bins=bins, alpha=0.6, label="Weighted Louvain")
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("Community size (log scale)"); plt.ylabel("Number of communities (log scale)")
    plt.title("Weighted vs Unweighted Community Size Distribution"); plt.legend(); plt.grid(alpha=0.2); plt.tight_layout()
    plt.savefig(chart_dir / "02_community_size_distribution.png", dpi=300, bbox_inches="tight"); plt.close()

    # Seed stability matrices for both variants
    seeds = [11, 22, 33, 42, 52]
    def stability(weight_option):
        partitions = []
        for seed in seeds:
            part = nx.community.louvain_communities(graph, weight=weight_option, resolution=1, seed=seed)
            labels = {node: idx for idx, group in enumerate(part) for node in group}
            partitions.append(labels)
        order = sorted(graph.nodes())
        matrix = np.zeros((len(seeds), len(seeds)))
        for i in range(len(seeds)):
            for j in range(len(seeds)):
                matrix[i, j] = adjusted_rand_score([partitions[i][n] for n in order], [partitions[j][n] for n in order])
        return matrix
    for weight_option, name, cmap in [(None, "unweighted", "Blues"), ("weight", "weighted", "Oranges")]:
        matrix = stability(weight_option)
        pd.DataFrame(matrix, index=seeds, columns=seeds).to_csv(chart_dir / f"{name}_seed_stability_ari.csv")
        plt.figure(figsize=(8, 6)); sns.heatmap(matrix, annot=True, fmt=".3f", cmap=cmap, vmin=0, vmax=1, xticklabels=seeds, yticklabels=seeds)
        plt.title(f"{name.title()} Louvain - Seed Stability (ARI)"); plt.xlabel("Random seed"); plt.ylabel("Random seed"); plt.tight_layout()
        stability_name = f"03{'a' if name=='unweighted' else 'b'}_{name}_seed_stability_ari.png"
        plt.savefig(chart_dir / stability_name, dpi=300, bbox_inches="tight")
        plt.savefig(updated_dir / stability_name, dpi=300, bbox_inches="tight")
        plt.close()

    # Ring co-occurrence heatmap
    comm_ring = eval_df.dropna(subset=["fraud_ring_id"]).groupby(["community_id", "fraud_ring_id"])["customer_id"].nunique().reset_index(name="member_count")
    ring_ids = sorted(fraud_rings["fraud_ring_id"].unique())
    co = pd.DataFrame(0, index=ring_ids, columns=ring_ids)
    for _, group in comm_ring.groupby("community_id"):
        ring_ids_here = group["fraud_ring_id"].tolist()
        for r1, r2 in combinations(ring_ids_here, 2):
            co.loc[r1, r2] += 1; co.loc[r2, r1] += 1
    plt.figure(figsize=(15, 12)); sns.heatmap(co, cmap="Reds", linewidths=0.2, square=True)
    plt.title("Known Fraud-Ring Co-occurrence Across Communities"); plt.xlabel("Fraud ring"); plt.ylabel("Fraud ring"); plt.tight_layout()
    plt.savefig(chart_dir / "04_mixed_fraud_ring_connections.png", dpi=300, bbox_inches="tight"); plt.close()

    # Updated charts: same data, cleaner categorical-size chart and ring co-occurrence graph
    categories = ["1 customer", "2-5 customers", "6-10 customers", "11-25 customers", ">25 customers"]
    def size_counts(sizes):
        return [int((sizes == 1).sum()), int(sizes.between(2, 5).sum()), int(sizes.between(6, 10).sum()), int(sizes.between(11, 25).sum()), int((sizes > 25).sum())]
    ws, us = weighted_assign.groupby("community_id").size(), unweighted_assign.groupby("community_id").size()
    x = np.arange(len(categories)); width = 0.36
    fig, ax = plt.subplots(figsize=(11, 7))
    b1 = ax.bar(x-width/2, size_counts(us), width, label="Unweighted Louvain")
    b2 = ax.bar(x+width/2, size_counts(ws), width, label="Weighted Louvain")
    ax.bar_label(b1, padding=3); ax.bar_label(b2, padding=3)
    ax.set_xlabel("Community size category"); ax.set_ylabel("Number of communities")
    ax.set_title("Weighted vs Unweighted Community Size Distribution"); ax.set_xticks(x); ax.set_xticklabels(categories); ax.legend(); ax.grid(axis="y", alpha=0.2)
    ax.text(0.5, 0.96, f"Weighted vs unweighted partition ARI = {adjusted_rand_score(weighted_assign.sort_values('customer_id')['community_id'], unweighted_assign.sort_values('customer_id')['community_id']):.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=10)
    plt.tight_layout(); plt.savefig(updated_dir / "02_improved_community_size_comparison.png", dpi=300, bbox_inches="tight"); plt.close()

    # ---------------------------------------------------------
    # CHART: FINAL IMPROVED COMMUNITY NETWORK
    # Reproduce the Charts_Updated_Final notebook version.
    # ---------------------------------------------------------

    community_ring_members = fraud_rings.merge(
        unweighted_assign, on="customer_id", how="left"
    )

    summary = community_ring_members.groupby("community_id").agg(
        ring_member_count=("customer_id", "nunique"),
        ring_count=("fraud_ring_id", "nunique")
    )

    summary["community_size"] = summary.index.map(
        unweighted_assign.groupby("community_id")["customer_id"].nunique()
    )

    chosen = summary.sort_values(
        ["ring_member_count", "ring_count", "community_size"],
        ascending=False
    ).index[0]

    members = set(
        unweighted_assign.loc[
            unweighted_assign["community_id"] == chosen,
            "customer_id"
        ]
    )

    H = graph.subgraph(members).copy()

    ring_sub = community_ring_members[
        community_ring_members["community_id"] == chosen
    ]

    ring_ids_sub = sorted(
        ring_sub["fraud_ring_id"].astype(str).unique()
    )

    cmap = plt.get_cmap("tab20")
    ring_colors = {
        rid: cmap(i % 20)
        for i, rid in enumerate(ring_ids_sub)
    }

    customer_ring = dict(
        zip(
            fraud_rings["customer_id"].astype(str),
            fraud_rings["fraud_ring_id"].astype(str)
        )
    )

    node_colors = [
        ring_colors.get(customer_ring.get(str(n)), "#D3D3D3")
        for n in H.nodes()
    ]

    plt.figure(figsize=(17, 12))

    pos = nx.spring_layout(
        H,
        seed=SEED,
        k=1.5,
        iterations=300
    )

    nx.draw_networkx_edges(
        H, pos,
        width=0.7,
        alpha=0.18,
        edge_color="grey"
    )

    nx.draw_networkx_nodes(
        H, pos,
        node_color=node_colors,
        node_size=95,
        edgecolors="white",
        linewidths=0.4
    )

    counts = ring_sub.groupby("fraud_ring_id")[
        "customer_id"
    ].nunique()

    handles = [
        plt.Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor=ring_colors[r],
            markersize=9,
            label=f"{r} ({counts[r]} members)"
        )
        for r in ring_ids_sub
    ]

    handles.append(
        plt.Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor="#D3D3D3",
            markersize=9,
            label="Customers not listed in a known ring"
        )
    )

    plt.legend(
        handles=handles,
        title="Customer groups",
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        frameon=True
    )

    plt.title(
        f"Known Fraud-Ring Members Within Community {chosen}",
        fontsize=16,
        pad=18
    )

    plt.figtext(
        0.5, 0.02,
        f"Community size: {H.number_of_nodes()} customers | "
        f"Known fraud rings represented: {len(ring_ids_sub)} | "
        f"Known ring members: {len(ring_sub)}",
        ha="center",
        fontsize=11
    )

    plt.axis("off")
    plt.tight_layout(rect=[0, 0.05, 0.82, 1])

    plt.savefig(
        final_dir / "01_improved_fraud_ring_network.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # ---------------------------------------------------------
    # CHART: INTERMEDIATE UPDATED COMMUNITY NETWORK
    # Reproduce the separate Charts_Updated notebook version.
    # ---------------------------------------------------------

    ring_nodes_by_id = {}

    for node in H.nodes():
        ring_id = customer_ring.get(str(node))
        if ring_id is not None:
            ring_nodes_by_id.setdefault(ring_id, []).append(node)

    non_ring_nodes = [
        node for node in H.nodes()
        if customer_ring.get(str(node)) is None
    ]

    represented_rings = sorted(ring_nodes_by_id.keys())

    cmap_updated = plt.cm.get_cmap(
        "nipy_spectral",
        max(len(represented_rings), 1)
    )

    ring_colours = {
        ring_id: cmap_updated(i)
        for i, ring_id in enumerate(represented_rings)
    }

    pos_updated = nx.spring_layout(
        H,
        seed=42,
        weight="weight",
        k=0.35,
        iterations=150
    )

    plt.figure(figsize=(15, 11))

    nx.draw_networkx_edges(
        H,
        pos_updated,
        alpha=0.25,
        width=0.8,
        edge_color="grey"
    )

    nx.draw_networkx_nodes(
        H,
        pos_updated,
        nodelist=non_ring_nodes,
        node_color="lightgrey",
        node_size=35,
        alpha=0.75
    )

    for ring_id, nodes in ring_nodes_by_id.items():
        nx.draw_networkx_nodes(
            H,
            pos_updated,
            nodelist=nodes,
            node_color=[ring_colours[ring_id]],
            node_size=100,
            edgecolors="black",
            linewidths=0.5
        )

    ring_node_labels = {
        node: node
        for nodes in ring_nodes_by_id.values()
        for node in nodes
    }

    nx.draw_networkx_labels(
        H,
        pos_updated,
        labels=ring_node_labels,
        font_size=6
    )

    legend_handles = [
        plt.Line2D(
            [0], [0],
            marker="o",
            color="w",
            markerfacecolor="lightgrey",
            markeredgecolor="grey",
            markersize=8,
            label="Non-ring customer"
        )
    ]

    for ring_id in represented_rings:
        legend_handles.append(
            plt.Line2D(
                [0], [0],
                marker="o",
                color="w",
                markerfacecolor=ring_colours[ring_id],
                markeredgecolor="black",
                markersize=8,
                label=ring_id
            )
        )

    plt.legend(
        handles=legend_handles,
        title="Customer category",
        loc="upper left",
        bbox_to_anchor=(1.01, 1)
    )

    plt.title(
        f"Customer Network - Community {chosen}\n"
        f"Customers: {len(H)} | "
        f"Known fraud rings: {len(represented_rings)} | "
        f"Ring members: {len(ring_node_labels)}",
        fontsize=13
    )

    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        updated_dir / "01_improved_fraud_ring_network.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # ---------------------------------------------------------
    # CHART: FRAUD-RING CO-OCCURRENCE NETWORK
    # Restore original 200 iterations and edge labels.
    # ---------------------------------------------------------

    ring_sizes = fraud_rings.groupby("fraud_ring_id")[
        "customer_id"
    ].nunique().to_dict()

    ring_graph = nx.Graph()

    for rid in sorted(ring_sizes):
        ring_graph.add_node(
            rid,
            ring_size=int(ring_sizes[rid])
        )

    for _, group in community_ring_members.groupby("community_id"):
        group_rings = sorted(
            group["fraud_ring_id"].astype(str).unique()
        )

        for r1, r2 in combinations(group_rings, 2):
            if ring_graph.has_edge(r1, r2):
                ring_graph[r1][r2]["shared_communities"] += 1
            else:
                ring_graph.add_edge(
                    r1, r2,
                    shared_communities=1
                )

    nx.write_graphml(
        ring_graph,
        updated_dir / "04_improved_fraud_ring_cooccurrence_network.graphml"
    )

    active = [
        n for n in ring_graph
        if ring_graph.degree(n) > 0
    ]

    ring_subgraph = ring_graph.subgraph(active).copy()

    if ring_subgraph.number_of_edges():
        pos = nx.spring_layout(
            ring_subgraph,
            seed=42,
            k=0.8,
            weight="shared_communities",
            iterations=200
        )

        plt.figure(figsize=(13, 10))

        node_sizes = [
            250 + ring_graph.nodes[n]["ring_size"] * 90
            for n in ring_subgraph.nodes()
        ]

        edge_widths = [
            1 + ring_subgraph[u][v]["shared_communities"] * 1.5
            for u, v in ring_subgraph.edges()
        ]

        nx.draw_networkx_edges(
            ring_subgraph,
            pos,
            width=edge_widths,
            alpha=0.45,
            edge_color="grey"
        )

        nx.draw_networkx_nodes(
            ring_subgraph,
            pos,
            node_size=node_sizes,
            node_color="skyblue",
            edgecolors="black",
            linewidths=0.8
        )

        nx.draw_networkx_labels(
            ring_subgraph,
            pos,
            font_size=8
        )

        edge_labels = {
            (u, v): d["shared_communities"]
            for u, v, d in ring_subgraph.edges(data=True)
        }

        nx.draw_networkx_edge_labels(
            ring_subgraph,
            pos,
            edge_labels=edge_labels,
            font_size=7
        )

        plt.title(
            "Known Fraud-Ring Co-occurrence Network\n"
            "Edge labels = Number of communities shared"
        )

        plt.axis("off")
        plt.tight_layout()

        plt.savefig(
            updated_dir / "04_improved_fraud_ring_cooccurrence_network.png",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

    # Final co-occurrence bar chart
    pair_counts: Counter = Counter()
    for _, group in community_ring_members.groupby("community_id"):
        for pair in combinations(sorted(group["fraud_ring_id"].astype(str).unique()), 2): pair_counts[pair] += 1
    pair_df = pd.DataFrame([{"ring_pair": f"{a} + {b}", "shared_communities": n} for (a,b),n in pair_counts.items()])
    if not pair_df.empty:
        pair_df = pair_df.sort_values(["shared_communities", "ring_pair"], ascending=[False, True])
        plot_df = pair_df.head(20).sort_values(["shared_communities", "ring_pair"], ascending=[True, False])
        plt.figure(figsize=(13, max(7, len(plot_df)*0.38))); bars = plt.barh(plot_df["ring_pair"], plot_df["shared_communities"]); plt.bar_label(bars, padding=4, fontsize=9)
        plt.xlabel("Number of Louvain communities shared"); plt.ylabel("Known fraud-ring pair")
        title = "Known Fraud-Ring Pairs Appearing in the Same Community" + (" (Top 20 pairs)" if len(pair_df)>20 else "")
        plt.title(title); plt.grid(axis="x", linestyle="--", alpha=0.3); plt.tight_layout()
        plt.savefig(final_dir / "04_improved_fraud_ring_cooccurrence.png", dpi=300, bbox_inches="tight"); plt.close()

    # Mixed-community composition CSV + stacked chart
    ring_with_comm = community_ring_members.copy()
    summary = ring_with_comm.groupby("community_id").agg(ring_count=("fraud_ring_id", "nunique"), ring_member_count=("customer_id", "nunique")).reset_index()
    mixed = summary[summary["ring_count"] > 1].sort_values("ring_member_count", ascending=True)
    mixed_members = ring_with_comm[ring_with_comm["community_id"].isin(mixed["community_id"])]
    composition = pd.crosstab(mixed_members["community_id"], mixed_members["fraud_ring_id"]).reindex(mixed["community_id"])
    composition.to_csv(final_dir / "04_mixed_community_ring_composition.csv")
    if not composition.empty:
        palette_names = ["tab20", "tab20b", "tab20c"]
        ring_palette = []
        for palette_name in palette_names:
            cmap = plt.get_cmap(palette_name); ring_palette.extend([cmap(i) for i in range(cmap.N)])
        colors = {rid: ring_palette[i % len(ring_palette)] for i, rid in enumerate(sorted(composition.columns))}
        fig_height = max(8, len(composition)*0.55); fig, ax = plt.subplots(figsize=(16, fig_height)); left = np.zeros(len(composition))
        for rid in sorted(composition.columns):
            vals = composition[rid].values
            ax.barh([str(x) for x in composition.index], vals, left=left, color=colors[rid], edgecolor="white", linewidth=0.6, label=rid)
            for j, val in enumerate(vals):
                if val >= 2: ax.text(left[j]+val/2, j, str(int(val)), ha="center", va="center", fontsize=8)
            left += vals
        for j, total in enumerate(left): ax.text(total+0.15, j, str(int(total)), va="center", fontsize=9, fontweight="bold")
        ax.set_title("Composition of Communities Containing Multiple Known Fraud Rings", fontsize=15, pad=18)
        ax.set_xlabel("Number of known fraud-ring members"); ax.set_ylabel("Louvain community ID"); ax.grid(axis="x", linestyle="--", alpha=0.3); ax.set_axisbelow(True)
        ax.legend(title="Known fraud ring", bbox_to_anchor=(1.02,1), loc="upper left", fontsize=8)
        plt.figtext(0.5,0.015,"Each bar represents one community. Coloured segments show members from each known ring.",ha="center",fontsize=9)
        plt.tight_layout(rect=[0,0.04,0.82,1]); plt.savefig(final_dir / "04_mixed_community_ring_composition.png", dpi=300, bbox_inches="tight"); plt.close()

    # Bundle each chart folder into an archive matching the historical artifact names.
    for folder, archive_name in [(chart_dir, "V2_1_Unsupervised_Charts.zip"), (updated_dir, "V2_1_Unsupervised_Charts_Updated.zip")]:
        with ZipFile(graph_root / archive_name, "w", ZIP_DEFLATED) as zf:
            for file in sorted(folder.glob("*.png")):
                zf.write(file, arcname=file.name)


def run_unsupervised(data_dir: Path, graph_root: Path) -> pd.DataFrame:
    graph_root.mkdir(parents=True, exist_ok=True)
    customers = pd.read_csv(data_dir / "customers.csv")
    relationships = pd.read_csv(data_dir / "customer_relationships.csv")
    transactions = pd.read_csv(data_dir / "transactions.csv")
    fraud_rings = pd.read_csv(data_dir / "fraud_rings.csv")
    for frame in [customers, relationships, transactions, fraud_rings]:
        if "customer_id" in frame.columns:
            frame["customer_id"] = frame["customer_id"].astype(str)
    fraud_rings["fraud_ring_id"] = fraud_rings["fraud_ring_id"].astype(str)

    graph_a = _build_graph_a(customers, relationships)
    nx.write_graphml(graph_a, graph_root / "customer_graph.graphml")
    edge_rows = []
    for customer_a, customer_b, attrs in graph_a.edges(data=True):
        edge_rows.append({
            "customer_id_1": str(customer_a),
            "customer_id_2": str(customer_b),
            "shared_device_count": int(attrs["shared_device_count"]),
            "shared_ip_count": int(attrs["shared_ip_count"]),
            "weight": int(attrs["weight"]),
        })
    pd.DataFrame(edge_rows, columns=[
        "customer_id_1", "customer_id_2", "shared_device_count", "shared_ip_count", "weight"
    ]).to_csv(
        graph_root / "customer_graph_edges.csv", index=False
    )

    weighted_communities = nx.community.louvain_communities(graph_a, weight="weight", resolution=1, seed=SEED)
    unweighted_communities = nx.community.louvain_communities(graph_a, weight=None, resolution=1, seed=SEED)
    weighted_assign, _, _ = _community_outputs(graph_a, weighted_communities, fraud_rings, graph_root, weighted=True)
    unweighted_assign, community_eval, ring_distribution = _community_outputs(graph_a, unweighted_communities, fraud_rings, graph_root, weighted=False)

    # Weighted/unweighted partition audit table
    weighted_sorted = weighted_assign.sort_values("customer_id")
    unweighted_sorted = unweighted_assign.sort_values("customer_id")
    partition_ari = adjusted_rand_score(weighted_sorted["community_id"], unweighted_sorted["community_id"])
    pd.DataFrame([{
        "customers_compared": len(weighted_assign),
        "weighted_communities": len(weighted_communities),
        "unweighted_communities": len(unweighted_communities),
        "adjusted_rand_index": partition_ari,
        "same_numeric_community_id_percentage": float((weighted_sorted["community_id"].to_numpy() == unweighted_sorted["community_id"].to_numpy()).mean() * 100),
    }]).to_csv(graph_root / "weighted_vs_unweighted_partition_comparison.csv", index=False)

    _create_graph_features(graph_a, relationships, unweighted_assign, graph_root / "customer_level_graph_features.csv")
    _build_merchant_graphs(graph_a, transactions, customers, fraud_rings, graph_root)
    neighbours = _behaviour_analysis(customers, transactions, graph_root)
    _build_graph_c(graph_a, customers, fraud_rings, neighbours, graph_root)
    _create_charts(graph_a, weighted_assign, unweighted_assign, fraud_rings, graph_root)

    edge_types = {
        "device_only_edges": sum(
            1 for _, _, attrs in graph_a.edges(data=True)
            if attrs["shared_device_count"] > 0 and attrs["shared_ip_count"] == 0
        ),
        "ip_only_edges": sum(
            1 for _, _, attrs in graph_a.edges(data=True)
            if attrs["shared_ip_count"] > 0 and attrs["shared_device_count"] == 0
        ),
        "both_device_and_ip_edges": sum(
            1 for _, _, attrs in graph_a.edges(data=True)
            if attrs["shared_device_count"] > 0 and attrs["shared_ip_count"] > 0
        ),
    }
    stats = {
        "nodes": graph_a.number_of_nodes(),
        "edges": graph_a.number_of_edges(),
        **edge_types,
        "connected_components": nx.number_connected_components(graph_a),
        "largest_connected_component": max(
            (len(component) for component in nx.connected_components(graph_a)),
            default=0,
        ),
        "isolated_customers": len(list(nx.isolates(graph_a))),
        "weighted_communities": len(weighted_communities),
        "unweighted_communities": len(unweighted_communities),
        "weighted_modularity": nx.community.modularity(graph_a, weighted_communities, weight="weight"),
        "unweighted_modularity": nx.community.modularity(graph_a, unweighted_communities, weight=None),
        "fraud_rings_fully_contained_in_unweighted_communities": int(ring_distribution["fully_in_one_community"].sum()),
        "fraud_rings_split_across_unweighted_communities": int((~ring_distribution["fully_in_one_community"]).sum()),
        "communities_with_known_ring_members": int((community_eval["ring_members"] > 0).sum()),
        "communities_with_multiple_known_rings": int((community_eval["distinct_fraud_rings"] > 1).sum()),
    }
    pd.DataFrame([stats]).to_csv(graph_root / "graph_A_summary.csv", index=False)
    print("Unsupervised stage completed:", stats)
    return pd.read_csv(graph_root / "customer_level_graph_features.csv")
