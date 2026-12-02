"""Perform unsupervised Louvain community analysis for fraud-ring relationships."""

from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from sklearn.metrics import adjusted_rand_score


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "generated"
OUTPUT_DIR = PROJECT_ROOT / "results" / "unsupervised_graph_analysis"
VISUALIZATION_DIR = OUTPUT_DIR / "visualizations"
SEED = 42
STABILITY_SEEDS = tuple(range(1, 11))


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    relationships = pd.read_csv(DATA_DIR / "customer_relationships.csv")
    rings = pd.read_csv(DATA_DIR / "fraud_rings.csv")

    required_relationship_columns = {"customer_id", "device_id", "ip_id"}
    missing = required_relationship_columns.difference(relationships.columns)
    if missing:
        raise ValueError(
            f"customer_relationships.csv is missing columns: {sorted(missing)}"
        )

    required_ring_columns = {"fraud_ring_id", "customer_id"}
    missing = required_ring_columns.difference(rings.columns)
    if missing:
        raise ValueError(f"fraud_rings.csv is missing columns: {sorted(missing)}")

    return relationships, rings


def build_graphs(
    relationships: pd.DataFrame,
) -> tuple[nx.Graph, nx.Graph]:
    """Build unweighted and inverse-frequency weighted customer graphs."""
    customers = relationships["customer_id"].dropna().astype(str).unique()
    unweighted = nx.Graph()
    weighted = nx.Graph()
    unweighted.add_nodes_from(customers)
    weighted.add_nodes_from(customers)

    for identifier_column in ("device_id", "ip_id"):
        for _, shared in relationships.groupby(identifier_column):
            member_ids = sorted(shared["customer_id"].dropna().astype(str).unique())
            if len(member_ids) < 2:
                continue

            identifier_weight = 1.0 / (len(member_ids) - 1)
            for source, target in combinations(member_ids, 2):
                if unweighted.has_edge(source, target):
                    unweighted[source][target]["weight"] = (
                        unweighted[source][target].get("weight", 0) + 1
                    )
                else:
                    unweighted.add_edge(source, target, weight=1)

                if weighted.has_edge(source, target):
                    weighted[source][target]["weight"] += identifier_weight
                else:
                    weighted.add_edge(source, target, weight=identifier_weight)

    return unweighted, weighted


def detect_communities(
    graph: nx.Graph,
    seed: int,
    weighted: bool,
) -> list[set[str]]:
    weight = "weight" if weighted else None
    return nx.community.louvain_communities(graph, weight=weight, seed=seed)


def community_assignments(
    communities: list[set[str]],
) -> dict[str, int]:
    return {
        customer_id: community_id
 for community_id, community in enumerate(communities)
        for customer_id in community
    }


def ring_recovery(
    assignments: dict[str, int],
    rings: pd.DataFrame,
) -> pd.DataFrame:
    """Measure how known ring members are distributed across communities."""
    ring_groups = rings.groupby("fraud_ring_id")["customer_id"].apply(
        lambda values: set(values.dropna().astype(str))
    )
    records = []
    for ring_id, members in ring_groups.items():
        community_ids = [
            assignments[member]
            for member in members
            if member in assignments
        ]
        community_counts = pd.Series(community_ids).value_counts()
        assigned_members = sum(member in assignments for member in members)
        dominant_community = int(community_counts.idxmax()) if not community_counts.empty else None
        dominant_count = int(community_counts.max()) if not community_counts.empty else 0
        records.append(
            {
                "fraud_ring_id": ring_id,
                "ring_member_count": len(members),
                "assigned_member_count": assigned_members,
                "community_count": len(community_counts),
                "dominant_community": dominant_community,
                "dominant_member_count": dominant_count,
                "recovery_ratio": dominant_count / assigned_members if assigned_members else 0.0,
            }
        )
    return pd.DataFrame(records)


def community_summary(
    graph: nx.Graph,
    communities: list[set[str]],
    approach: str,
) -> pd.DataFrame:
    sizes = [len(community) for community in communities]
    weight = "weight" if approach == "weighted" else None
    return pd.DataFrame(
        [
            {
                "approach": approach,
                "customer_count": graph.number_of_nodes(),
                "edge_count": graph.number_of_edges(),
                "community_count": len(communities),
                "largest_community": max(sizes, default=0),
                "average_community_size": sum(sizes) / len(sizes) if sizes else 0.0,
                "modularity": nx.community.modularity(graph, communities, weight=weight),
            }
        ]
    )


def stability_analysis(
    graph: nx.Graph,
    weighted: bool,
) -> tuple[pd.DataFrame, dict[int, dict[str, int]]]:
    runs = {}
    for seed in STABILITY_SEEDS:
        communities = detect_communities(graph, seed=seed, weighted=weighted)
        assignments = community_assignments(communities)
        runs[seed] = assignments

    customers = sorted(set().union(*(set(assignments) for assignments in runs.values())))
    ari_matrix = pd.DataFrame(
        index=STABILITY_SEEDS,
        columns=STABILITY_SEEDS,
        dtype=float,
    )

    for seed_a, assignments_a in runs.items():
        labels_a = [assignments_a.get(customer, -1) for customer in customers]
        for seed_b, assignments_b in runs.items():
            labels_b = [assignments_b.get(customer, -1) for customer in customers]
            ari_matrix.loc[seed_a, seed_b] = adjusted_rand_score(labels_a, labels_b)

    return ari_matrix, runs


def generate_community_size_plot(
    unweighted_communities: list[set[str]],
    weighted_communities: list[set[str]],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for axis, communities, title in (
        (axes[0], unweighted_communities, "Unweighted"),
        (axes[1], weighted_communities, "Weighted"),
    ):
        sizes = [len(community) for community in communities]
        axis.hist(sizes, bins=30, color="#4C78A8", edgecolor="white")
        axis.set_title(f"{title} community-size distribution")
        axis.set_xlabel("Community size")
        axis.set_ylabel("Number of communities")
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        VISUALIZATION_DIR / "02_community_size_distribution.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def generate_ari_heatmap(
    ari_matrix: pd.DataFrame,
    approach: str,
) -> None:
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(ari_matrix.to_numpy(dtype=float), cmap="YlGnBu", vmin=0, vmax=1)
    axis.set_xticks(range(len(ari_matrix.columns)), labels=ari_matrix.columns)
    axis.set_yticks(range(len(ari_matrix.index)), labels=ari_matrix.index)
    axis.set_xlabel("Louvain run")
    axis.set_ylabel("Louvain run")
    axis.set_title(f"{approach.title()} Louvain seed stability (ARI)")
    fig.colorbar(image, ax=axis, label="Adjusted Rand Index")

    for row in range(ari_matrix.shape[0]):
        for column in range(ari_matrix.shape[1]):
            value = ari_matrix.iloc[row, column]
            axis.text(
                column,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=7,
                color="black",
            )

    fig.tight_layout()
    fig.savefig(
        VISUALIZATION_DIR / f"03{'a' if approach == 'unweighted' else 'b'}_{approach}_seed_stability_ari.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def generate_mixed_ring_analysis(
    graph: nx.Graph,
    assignments: dict[str, int],
    rings: pd.DataFrame,
) -> pd.DataFrame:
    ring_members = {
        ring_id: set(group["customer_id"].dropna().astype(str))
        for ring_id, group in rings.groupby("fraud_ring_id")
    }
    records = []

    for ring_a, ring_b in combinations(sorted(ring_members), 2):
        members_a = ring_members[ring_a] & set(assignments)
        members_b = ring_members[ring_b] & set(assignments)
        community_pairs = {
            (assignments[member_a], assignments[member_b])
            for member_a in members_a
            for member_b in members_b
            if member_a in graph
            and member_b in graph
        }
        if not community_pairs:
            continue

        shared_community = any(
            community_a == community_b
            for community_a, community_b in community_pairs
        )
        if not shared_community:
            continue

        shortest = None
        shortest_nodes = None
        for member_a in members_a:
            for member_b in members_b:
                if member_a not in graph or member_b not in graph:
                    continue
                try:
                    path = nx.shortest_path(graph, member_a, member_b)
                except nx.NetworkXNoPath:
                    continue
                if shortest is None or len(path) < len(shortest):
                    shortest = path
                    shortest_nodes = (member_a, member_b)

        if shortest is None:
            continue

        direct_shared_identifiers = []
        relationships = pd.read_csv(DATA_DIR / "customer_relationships.csv")
        source, target = shortest_nodes
        source_row = relationships[relationships["customer_id"].astype(str) == source]
        target_row = relationships[relationships["customer_id"].astype(str) == target]
        for identifier_column in ("device_id", "ip_id"):
            source_ids = set(source_row[identifier_column].dropna().astype(str))
            target_ids = set(target_row[identifier_column].dropna().astype(str))
            direct_shared_identifiers.extend(sorted(source_ids & target_ids))

        records.append(
            {
                "fraud_ring_a": ring_a,
                "fraud_ring_b": ring_b,
                "source_customer": source,
                "target_customer": target,
                "community_id": assignments[source],
                "shortest_path_customer_steps": len(shortest) - 1,
                "connection_type": "direct" if len(shortest) == 2 else "indirect",
                "shared_identifier_count": len(direct_shared_identifiers),
                "shared_identifiers": ";".join(direct_shared_identifiers),
            }
        )

    return pd.DataFrame(records)


def generate_community_168_plot(
    graph: nx.Graph,
    assignments: dict[str, int],
    rings: pd.DataFrame,
) -> None:
    if 168 not in set(assignments.values()):
        return

    customers = {
        customer_id
        for customer_id, community_id in assignments.items()
        if community_id == 168
    }
    subgraph = graph.subgraph(customers).copy()
    customer_to_ring = {
        str(customer_id): ring_id
        for customer_id, ring_id in rings.groupby("customer_id")["fraud_ring_id"].first().items()
    }

    fig, axis = plt.subplots(figsize=(12, 10))
    pos = nx.spring_layout(subgraph, seed=SEED)
    ring_colors = {
        customer_id: "#E45756"
        if str(customer_id) in customer_to_ring
        else "#A0A0A0"
        for customer_id in subgraph.nodes
    }
    nx.draw_networkx_nodes(
        subgraph,
        pos,
        node_color=[ring_colors[node] for node in subgraph.nodes],
        node_size=35,
        alpha=0.9,
        ax=axis,
    )
    nx.draw_networkx_edges(subgraph, pos, alpha=0.15, width=0.5, ax=axis)
    axis.set_title("Community 168 fraud-ring network")
    axis.axis("off")
    fig.tight_layout()
    fig.savefig(
        VISUALIZATION_DIR / "01_community_168_fraud_ring_network.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def generate_mixed_ring_plot(mixed_rings: pd.DataFrame) -> None:
    if mixed_rings.empty:
        return

    fig, axis = plt.subplots(figsize=(12, 8))
    positions = nx.spring_layout(nx.MultiGraph(), seed=SEED)
    ring_graph = nx.Graph()
    for _, row in mixed_rings.iterrows():
        ring_graph.add_edge(
            row["fraud_ring_a"],
            row["fraud_ring_b"],
            connection_type=row["connection_type"],
        )
    positions = nx.spring_layout(ring_graph, seed=SEED)
    direct_edges = [
        edge for edge in ring_graph.edges
        if ring_graph.edges[edge]["connection_type"] == "direct"
    ]
    indirect_edges = [
        edge for edge in ring_graph.edges
        if ring_graph.edges[edge]["connection_type"] != "direct"
    ]
    nx.draw_networkx_nodes(ring_graph, positions, node_size=700, node_color="#4C78A8", ax=axis)
    nx.draw_networkx_labels(ring_graph, positions, font_size=8, ax=axis)
    nx.draw_networkx_edges(
        ring_graph,
        positions,
        edgelist=direct_edges,
        edge_color="#E45756",
        width=2.5,
        ax=axis,
    )
    nx.draw_networkx_edges(
        ring_graph,
        positions,
        edgelist=indirect_edges,
        edge_color="#888888",
        width=1.5,
        style="dashed",
        ax=axis,
    )
    axis.set_title("Mixed fraud-ring community connections")
    axis.axis("off")
    fig.tight_layout()
    fig.savefig(
        VISUALIZATION_DIR / "04_mixed_fraud_ring_connections.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)


def export_assignments(
    assignments: dict[str, int],
    filename: str,
) -> None:
    pd.DataFrame(
        (
            {"customer_id": customer_id, "community_id": community_id}
            for customer_id, community_id in sorted(assignments.items())
        )
    ).to_csv(OUTPUT_DIR / filename, index=False)


def export_html_image(filename: str, title: str, image_filename: str) -> None:
    html = (
        "<html><head><meta charset=\"utf-8\"><title>"
        f"{title}</title></head><body>"
        f"<h1>{title}</h1>"
        f'<img src="{image_filename}" style="max-width:100%;height:auto">'
        "</body></html>"
    )
    (VISUALIZATION_DIR / filename).write_text(html, encoding="utf-8")


def main() -> None:
    relationships, rings = load_data()
    unweighted_graph, weighted_graph = build_graphs(relationships)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VISUALIZATION_DIR.mkdir(parents=True, exist_ok=True)

    unweighted_communities = detect_communities(
        unweighted_graph,
        seed=SEED,
        weighted=False,
    )
    weighted_communities = detect_communities(
        weighted_graph,
        seed=SEED,
        weighted=True,
    )
    unweighted_assignments = community_assignments(unweighted_communities)
    weighted_assignments = community_assignments(weighted_communities)

    export_assignments(
        unweighted_assignments,
        "unweighted_customer_community_assignments.csv",
    )
    export_assignments(
        weighted_assignments,
        "weighted_customer_community_assignments.csv",
    )

    summaries = pd.concat(
        [
            community_summary(
                unweighted_graph,
                unweighted_communities,
                "unweighted",
            ),
            community_summary(
                weighted_graph,
                weighted_communities,
                "weighted",
            ),
        ],
        ignore_index=True,
    )
    summaries.to_csv(OUTPUT_DIR / "community_level_summary.csv", index=False)

    unweighted_recovery = ring_recovery(unweighted_assignments, rings)
    weighted_recovery = ring_recovery(weighted_assignments, rings)
    ring_recovery_output = unweighted_recovery.merge(
        weighted_recovery,
        on="fraud_ring_id",
        suffixes=("_unweighted", "_weighted"),
    )
    ring_recovery_output.to_csv(
        OUTPUT_DIR / "fraud_ring_recovery_evaluation.csv",
        index=False,
    )

    unweighted_ari, _ = stability_analysis(unweighted_graph, weighted=False)
    weighted_ari, _ = stability_analysis(weighted_graph, weighted=True)
    unweighted_ari.to_csv(OUTPUT_DIR / "unweighted_ari_matrix.csv")
    weighted_ari.to_csv(OUTPUT_DIR / "weighted_ari_matrix.csv")

    generate_community_size_plot(
        unweighted_communities,
        weighted_communities,
    )
    generate_ari_heatmap(unweighted_ari, "unweighted")
    generate_ari_heatmap(weighted_ari, "weighted")
    generate_community_168_plot(
        unweighted_graph,
        unweighted_assignments,
        rings,
    )

    mixed_rings = generate_mixed_ring_analysis(
        unweighted_graph,
        unweighted_assignments,
        rings,
    )
    mixed_rings.to_csv(
        OUTPUT_DIR / "mixed_fraud_ring_connection_analysis.csv",
        index=False,
    )
    generate_mixed_ring_plot(mixed_rings)

    export_html_image(
        "01_community_168_fraud_ring_network.html",
        "Community 168 Fraud-Ring Network",
        "01_community_168_fraud_ring_network.png",
    )
    export_html_image(
        "02_community_size_distribution.html",
        "Community Size Distribution",
        "02_community_size_distribution.png",
    )
    export_html_image(
        "04_mixed_fraud_ring_connections.html",
        "Mixed Fraud-Ring Connections",
        "04_mixed_fraud_ring_connections.png",
    )
    (VISUALIZATION_DIR / "03_seed_stability_ari_heatmaps.html").write_text(
        "<html><head><meta charset=\"utf-8\"><title>ARI Stability Heatmaps</title></head>"
        "<body><h1>ARI Stability Heatmaps</h1>"
        '<img src="03a_unweighted_seed_stability_ari.png" style="max-width:49%">'
        '<img src="03b_weighted_seed_stability_ari.png" style="max-width:49%">'
        "</body></html>",
        encoding="utf-8",
    )

    print("UNSUPERVISED GRAPH COMMUNITY ANALYSIS")
    print(summaries.to_string(index=False))
    print(f"Exports written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()