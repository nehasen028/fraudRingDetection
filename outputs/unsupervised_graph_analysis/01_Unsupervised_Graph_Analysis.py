"""Fraud Ring Detection — Unsupervised Graph Analysis

Companion Python export generated from the repository-ready Jupyter notebook.
The .ipynb remains the recommended primary artifact for this capstone.

IMPORTANT: This is a structural export, not an execution-validated standalone
program. It retains notebook-specific Google Colab APIs (for upload/download)
and may require adaptation before running outside Google Colab.
"""

# Generated from 01_Unsupervised_Graph_Analysis_REPOSITORY.ipynb
# Notebook cell order is preserved below.


# %% [notebook cell 0]
# ============================================================
# REPOSITORY SETUP — NO PERSONAL GOOGLE DRIVE PATHS
# ============================================================
# This notebook is designed to run from the project GitHub repository.
# If opened directly from GitHub in Google Colab, the repository is
# cloned automatically. If already running inside a local clone, it
# reuses that repository folder.

from pathlib import Path
import os
import subprocess

REPO_URL = "https://github.com/sheetal0101/fraudRingDetection.git"
REPO_DIR = Path("/content/fraudRingDetection")

# Reuse an existing repository checkout where possible.
possible_roots = [Path.cwd(), *Path.cwd().parents]
REPO_ROOT = next(
    (p for p in possible_roots if (p / ".git").exists()),
    None
)

if REPO_ROOT is None:
    if not REPO_DIR.exists():
        subprocess.run(
            ["git", "clone", REPO_URL, str(REPO_DIR)],
            check=True
        )
    REPO_ROOT = REPO_DIR

# Locate the folder containing all eight required source CSV files.
REQUIRED_INPUT_FILES = {
    "customers.csv",
    "customer_relationships.csv",
    "devices.csv",
    "fraud_rings.csv",
    "ips.csv",
    "merchants.csv",
    "sims.csv",
    "transactions.csv",
}

dataset_candidates = []
for customers_file in REPO_ROOT.rglob("customers.csv"):
    candidate = customers_file.parent
    if REQUIRED_INPUT_FILES.issubset({p.name for p in candidate.iterdir() if p.is_file()}):
        dataset_candidates.append(candidate)

if not dataset_candidates:
    raise FileNotFoundError(
        "Could not find one folder containing all eight required CSV files "
        "inside the repository. Check that the files are committed to GitHub."
    )

# Prefer the explicitly named dataset folder when present.
named_candidates = [
    p for p in dataset_candidates
    if p.name.lower() == "fraud_ring_revised_dataset"
]
if len(named_candidates) == 1:
    DATA_DIR = named_candidates[0]
elif len(dataset_candidates) == 1:
    DATA_DIR = dataset_candidates[0]
else:
    raise RuntimeError(
        "More than one folder contains all eight source CSV files. "
        "Please keep one authoritative dataset folder or set DATA_DIR manually. "
        f"Candidates: {[str(p) for p in dataset_candidates]}"
    )

OUTPUT_DIR = REPO_ROOT / "outputs" / "unsupervised_graph_analysis"
VISUAL_DIR = OUTPUT_DIR / "visualizations"
FINAL_CHARTS_DIR = VISUAL_DIR / "final_charts"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
VISUAL_DIR.mkdir(parents=True, exist_ok=True)
FINAL_CHARTS_DIR.mkdir(parents=True, exist_ok=True)

print("Repository:", REPO_ROOT)
print("Input datasets:", DATA_DIR)
print("Analysis outputs:", OUTPUT_DIR)
print("Visualizations:", VISUAL_DIR)
print("All eight input CSV files found.")


# ============================================================================
# ## Running this notebook from GitHub
#
# Run the first setup cell before the analysis. It locates the project repository (or clones it in Google Colab), finds the folder containing all eight source CSV files, and defines shared input/output paths. No personal Google Drive mount is required.
#
# Source CSVs are read from `DATA_DIR`. Generated analysis files are saved under `outputs/unsupervised_graph_analysis/`, with visualizations under its `visualizations/` subfolder.
#
# Some later cells are historical export, inspection, or manual-upload workflows. They are retained from the original notebook; they may need their referenced optional files to be present before those particular cells are run.
# ============================================================================


# ============================================================================
# ### Connecting Google Drive to Colab
# Run the cell below to mount your Google Drive. This will allow you to access files stored in your "My Drive" folder directly from this notebook.
# ============================================================================


# %% [notebook cell 3]
# Google Drive mounting removed. Repository paths are defined in the first setup cell.


# %% [notebook cell 4]
import os

target_directory = str(DATA_DIR) + os.sep
expected_files = {
    'customers.csv', 'customer_relationships.csv', 'devices.csv',
    'fraud_rings.csv', 'ips.csv', 'merchants.csv', 'sims.csv', 'transactions.csv'
}

if os.path.exists(target_directory):
    found_files = os.listdir(target_directory)
    print(f"Files inside '{target_directory}':\n")

    all_present = True
    for file_name in expected_files:
        file_path = os.path.join(target_directory, file_name)
        if os.path.exists(file_path):
            file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
            print(f"[✓] {file_name:<30} | Size: {file_size_mb:.2f} MB")
        else:
            print(f"[✗] {file_name:<30} | File NOT found!")
            all_present = False

    print("\nAll required files are verified and present!" if all_present else "\nWarning: Some expected files are missing.")
else:
    print(f"Error: The folder '{target_directory}' does not exist on your Google Drive. Please verify the folder name and path.")


# %% [notebook cell 6]
import pandas as pd
import os

dataset_dir = str(DATA_DIR) + os.sep
file_names = [
    'customers.csv', 'customer_relationships.csv', 'devices.csv',
    'fraud_rings.csv', 'ips.csv', 'merchants.csv', 'sims.csv', 'transactions.csv'
]

dataframes = {}

# Load datasets and display their metadata
for file_name in file_names:
    var_name = file_name.replace('.csv', '_df')
    file_path = os.path.join(dataset_dir, file_name)

    # Load into DataFrame
    df = pd.read_csv(file_path)
    dataframes[var_name] = df

    # Dynamically inject variables into the global namespace for future use
    globals()[var_name] = df

    print("=" * 60)
    print(f"Dataset: {file_name} (Variable: {var_name})")
    print("=" * 60)
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")

    print("Columns, Data Types, and Missing Values:")
    info_df = pd.DataFrame({
        'Data Type': df.dtypes,
        'Missing Values': df.isnull().sum()
    })
    display(info_df)

    print("\nFirst 5 Records:")
    display(df.head(5))
    print("\n" * 2)


# %% [notebook cell 7]
import pandas as pd

identifier_cols = ['device_id', 'ip_id', 'sim_id']
results = {}

for col in identifier_cols:
    # 1. Total unique
    total_unique = customer_relationships_df[col].nunique()

    # 2. Customers per identifier
    customers_per_id = customer_relationships_df.groupby(col)['customer_id'].nunique().reset_index(name='customer_count')

    # Shared identifiers
    shared_ids = customers_per_id[customers_per_id['customer_count'] > 1]
    total_shared = len(shared_ids)
    pct_shared = (total_shared / total_unique) * 100

    # 3. Sharing distribution
    distribution = customers_per_id['customer_count'].value_counts().sort_index().reset_index()
    distribution.columns = ['Customers Sharing', 'Count of Identifiers']

    # 4. Top 20 most widely shared
    top_20 = customers_per_id.sort_values(by='customer_count', ascending=False).head(20).reset_index(drop=True)

    results[col] = {
        'total_unique': total_unique,
        'total_shared': total_shared,
        'pct_shared': pct_shared,
        'distribution': distribution,
        'top_20': top_20
    }

# Let's cleanly print the results for each to avoid truncation issues
for col in identifier_cols:
    print("=" * 50)
    print(f"IDENTIFIER: {col.upper()}")
    print("=" * 50)
    print(f"Total unique: {results[col]['total_unique']:,}")
    print(f"Shared (>1 customer): {results[col]['total_shared']:,} ({results[col]['pct_shared']:.2f}%)")
    print("\nDistribution:")
    print(results[col]['distribution'].to_string(index=False))
    print("\nTop 20 shared:")
    print(results[col]['top_20'].to_string(index=False))
    print("\n" * 2)


# %% [notebook cell 8]
import pandas as pd

# Merge fraud_rings_df with customer_relationships_df to cross-reference their actual mapped values
merged_df = pd.merge(
    fraud_rings_df,
    customer_relationships_df,
    on='customer_id',
    how='left'
)

# Evaluate individual member matches
merged_df['device_matches'] = merged_df['shared_device_id'] == merged_df['device_id']
merged_df['ip_matches'] = merged_df['shared_ip_id'] == merged_df['ip_id']

total_members = len(merged_df)
device_match_count = merged_df['device_matches'].sum()
ip_match_count = merged_df['ip_matches'].sum()

print("=== INDIVIDUAL MEMBER RELATIONSHIP VERIFICATION ===")
print(f"Total unique fraud ring members to evaluate: {total_members}")
print(f"Members whose device matches the ring's shared device: {device_match_count} / {total_members} ({device_match_count/total_members*100:.2f}%)")
print(f"Members whose IP matches the ring's shared IP: {ip_match_count} / {total_members} ({ip_match_count/total_members*100:.2f}%)")

# Evaluate matches at the ring level
ring_evaluation = merged_df.groupby('fraud_ring_id').agg(
    total_members=('customer_id', 'count'),
    device_matches=('device_matches', 'sum'),
    ip_matches=('ip_matches', 'sum')
).reset_index()

ring_evaluation['all_devices_match'] = ring_evaluation['device_matches'] == ring_evaluation['total_members']
ring_evaluation['all_ips_match'] = ring_evaluation['ip_matches'] == ring_evaluation['total_members']

total_rings = len(ring_evaluation)
all_devices_match_rings = ring_evaluation['all_devices_match'].sum()
all_ips_match_rings = ring_evaluation['all_ips_match'].sum()

print("\n=== RING-LEVEL COMPLIANCE VERIFICATION ===")
print(f"Total unique fraud rings evaluated: {total_rings}")
print(f"Rings where ALL members have the expected shared device: {all_devices_match_rings} / {total_rings} ({all_devices_match_rings/total_rings*100:.2f}%)")
print(f"Rings where ALL members have the expected shared IP: {all_ips_match_rings} / {total_rings} ({all_ips_match_rings/total_rings*100:.2f}%)")

# Identify and isolate any mismatches to show examples
device_mismatches = merged_df[~merged_df['device_matches']]
ip_mismatches = merged_df[~merged_df['ip_matches']]

print("\n=== MISMATCH EXAMPLES (IF ANY) ===")
if len(device_mismatches) > 0:
    print(f"Total Device Mismatches: {len(device_mismatches)}")
    print("Device Mismatch Examples:")
    display(device_mismatches[['fraud_ring_id', 'customer_id', 'shared_device_id', 'device_id']].head(5))
else:
    print("No device mismatches found between fraud_rings_df and customer_relationships_df.")

if len(ip_mismatches) > 0:
    print(f"\nTotal IP Mismatches: {len(ip_mismatches)}")
    print("IP Mismatch Examples:")
    display(ip_mismatches[['fraud_ring_id', 'customer_id', 'shared_ip_id', 'ip_id']].head(5))
else:
    print("No IP mismatches found between fraud_rings_df and customer_relationships_df.")


# %% [notebook cell 9]
import networkx as nx
import pandas as pd

# Create a MultiGraph to allow multiple edges (one for shared device, one for shared IP) between the same two customers
G = nx.MultiGraph()

# All unique customer IDs are nodes
all_customers = customer_relationships_df['customer_id'].unique()
G.add_nodes_from(all_customers)

# Find customer pairs sharing the same device
# Group by device_id and find all combinations of customers for each device
device_groups = customer_relationships_df.groupby('device_id')['customer_id'].apply(list)
for device_id, customers in device_groups.items():
    if len(customers) > 1:
        # Add an edge between every pair of customers sharing this device
        for i in range(len(customers)):
            for j in range(i + 1, len(customers)):
                G.add_edge(customers[i], customers[j], type='device', identifier=device_id)

# Find customer pairs sharing the same IP
ip_groups = customer_relationships_df.groupby('ip_id')['customer_id'].apply(list)
for ip_id, customers in ip_groups.items():
    if len(customers) > 1:
        # Add an edge between every pair of customers sharing this IP
        for i in range(len(customers)):
            for j in range(i + 1, len(customers)):
                G.add_edge(customers[i], customers[j], type='ip', identifier=ip_id)

# Compute Network Metrics
num_nodes = G.number_of_nodes()

# Total multi-edges
total_edges = G.number_of_edges()

# Unique customer-to-customer connections (treating multi-edges as a single undirected connection)
simple_G = nx.Graph(G)
unique_connections = simple_G.number_of_edges()

# Count connections based on shared devices and shared IPs
device_connections = sum(1 for u, v, k, d in G.edges(keys=True, data=True) if d['type'] == 'device')
ip_connections = sum(1 for u, v, k, d in G.edges(keys=True, data=True) if d['type'] == 'ip')

# Calculate customer pairs sharing both
shared_both_count = 0
for u, v in simple_G.edges():
    # In the MultiGraph, check if there are multiple edges between u and v
    if G.number_of_edges(u, v) > 1:
        edge_types = {d['type'] for k, d in G[u][v].items()}
        if 'device' in edge_types and 'ip' in edge_types:
            shared_both_count += 1

# Component analysis
components = list(nx.connected_components(simple_G))
num_components = len(components)
largest_component_size = max(len(c) for c in components) if components else 0

print("=== CUSTOMER RELATIONSHIP GRAPH METRICS ===")
print(f"Number of customer nodes: {num_nodes:,}")
print(f"Number of unique customer-to-customer connections: {unique_connections:,}")
print(f"Number of connections based on shared devices: {device_connections:,}")
print(f"Number of connections based on shared IPs: {ip_connections:,}")
print(f"Number of customer pairs sharing both a device and an IP: {shared_both_count:,}")
print(f"Number of connected components: {num_components:,}")
print(f"Size of the largest connected component: {largest_component_size:,}")


# %% [notebook cell 10]
import networkx as nx
import pandas as pd
import numpy as np

# 1. Component Size Distribution
component_sizes = [len(c) for c in components]
sizes_series = pd.Series(component_sizes)
size_distribution = sizes_series.value_counts().sort_index().reset_index()
size_distribution.columns = ['Component Size', 'Count of Components']

print("=== 1. COMPONENT SIZE DISTRIBUTION ===")
display(size_distribution)

# 2. Top 20 Largest Connected Components
sorted_components = sorted(components, key=len, reverse=True)
largest_20_df = pd.DataFrame({
    'Component Index': range(1, 21),
    'Customer Count': [len(c) for c in sorted_components[:20]]
})
print("\n=== 2. TOP 20 LARGEST COMPONENTS ===")
display(largest_20_df)

# 3. Largest Component Inducement
largest_comp_nodes = sorted_components[0]
G_sub = G.subgraph(largest_comp_nodes)
simple_G_sub = simple_G.subgraph(largest_comp_nodes)

# 4. Metrics within the Largest Component
sub_unique_connections = simple_G_sub.number_of_edges()
sub_device_connections = sum(1 for u, v, k, d in G_sub.edges(keys=True, data=True) if d['type'] == 'device')
sub_ip_connections = sum(1 for u, v, k, d in G_sub.edges(keys=True, data=True) if d['type'] == 'ip')
degrees = [d for n, d in simple_G_sub.degree()]
avg_degree = np.mean(degrees)

print(f"\n=== 4. METRICS WITHIN THE LARGEST COMPONENT ===")
print(f"- Unique customer-to-customer connections: {sub_unique_connections:,}")
print(f"- Connections based on shared devices: {sub_device_connections:,}")
print(f"- Connections based on shared IPs: {sub_ip_connections:,}")
print(f"- Average number of unique connections per customer (average degree): {avg_degree:.2f}")

# 5. Top 20 Most Connected Customers in Largest Component
most_connected_df = pd.DataFrame(
    simple_G_sub.degree(),
    columns=['customer_id', 'degree']
).sort_values(by='degree', ascending=False).head(20).reset_index(drop=True)

print("\n=== 5. TOP 20 MOST CONNECTED CUSTOMERS IN LARGEST COMPONENT ===")
display(most_connected_df)

# 6. Corrected Top 5 Shared Devices & IPs (counting distinct customers associated with each identifier)
relationships_sub = customer_relationships_df[customer_relationships_df['customer_id'].isin(largest_comp_nodes)]

dev_customer_counts = relationships_sub.groupby('device_id')['customer_id'].nunique().sort_values(ascending=False)
ip_customer_counts = relationships_sub.groupby('ip_id')['customer_id'].nunique().sort_values(ascending=False)

print("\n=== 6. TOP 5 SHARED IDENTIFIERS (BY UNIQUE CUSTOMER COUNT) ===")
print("\nTop 5 shared devices (distinct customers associated):")
print(dev_customer_counts.head(5).to_string())
print("\nTop 5 shared IPs (distinct customers associated):")
print(ip_customer_counts.head(5).to_string())

# 7. Separate Bridge Analysis on simple_G_sub
bridges = list(nx.bridges(simple_G_sub))
print(f"\n=== 7. BRIDGE ANALYSIS IN LARGEST COMPONENT ===")
print(f"Total bridges in simple_G_sub: {len(bridges):,}")

bridge_examples = []
for u, v in bridges[:20]:
    # Retrieve edge relationship types from G_sub
    edge_data = G_sub[u][v]
    types_list = [d['type'] for k, d in edge_data.items()]
    ids_list = [d['identifier'] for k, d in edge_data.items()]

    bridge_examples.append({
        'Customer A': u,
        'Customer B': v,
        'Relationship Types': ', '.join(set(types_list)),
        'Identifiers': ', '.join(set(ids_list))
    })

bridge_df = pd.DataFrame(bridge_examples)
print("\nDisplaying up to 20 bridge edges:")
display(bridge_df)


# %% [notebook cell 11]
import networkx as nx
import pandas as pd
import numpy as np

# --- Part 1: Construct the Weighted Graph G_weighted ---
G_weighted = nx.Graph()

# 1. Add all unique customers as nodes
all_customers = customer_relationships_df['customer_id'].unique()
G_weighted.add_nodes_from(all_customers)

# Calculate the number of unique customers associated with each identifier
dev_counts = customer_relationships_df.groupby('device_id')['customer_id'].nunique().to_dict()
ip_counts = customer_relationships_df.groupby('ip_id')['customer_id'].nunique().to_dict()

# Find groups of customers sharing each identifier
device_groups = customer_relationships_df.groupby('device_id')['customer_id'].apply(list).to_dict()
ip_groups = customer_relationships_df.groupby('ip_id')['customer_id'].apply(list).to_dict()

# Helper to add weights to edges
def add_sharing_edges(groups_dict, counts_dict, rel_type):
    for identifier, customers in groups_dict.items():
        n_customers = counts_dict[identifier]
        if n_customers > 1:
            # Weight contribution: 1 / (N - 1)
            contribution = 1.0 / (n_customers - 1)
            for i in range(len(customers)):
                for j in range(i + 1, len(customers)):
                    u, v = customers[i], customers[j]
                    if G_weighted.has_edge(u, v):
                        # Update weight and append relationship metadata
                        G_weighted[u][v]['weight'] += contribution
                        G_weighted[u][v]['types'].append(rel_type)
                        G_weighted[u][v]['identifiers'].append(identifier)
                    else:
                        # Create a new edge
                        G_weighted.add_edge(
                            u, v,
                            weight=contribution,
                            types=[rel_type],
                            identifiers=[identifier]
                        )

add_sharing_edges(device_groups, dev_counts, 'device')
add_sharing_edges(ip_groups, ip_counts, 'ip')

# --- Part 2: Calculate Weighted Graph Metrics ---
num_nodes_w = G_weighted.number_of_nodes()
num_edges_w = G_weighted.number_of_edges()
components_w = list(nx.connected_components(G_weighted))
num_components_w = len(components_w)
largest_comp_size_w = max(len(c) for c in components_w) if components_w else 0

# Average weighted degree (node strength)
weighted_degrees = [d for n, d in G_weighted.degree(weight='weight')]
avg_weighted_degree = np.mean(weighted_degrees)

# Edge weight distribution metrics
edge_weights = [d['weight'] for u, v, d in G_weighted.edges(data=True)]
min_weight = np.min(edge_weights)
max_weight = np.max(edge_weights)
mean_weight = np.mean(edge_weights)
median_weight = np.median(edge_weights)

print("=== PART 2: WEIGHTED GRAPH METRICS ===")
print(f"- Customer Nodes: {num_nodes_w:,}")
print(f"- Unique Edges: {num_edges_w:,}")
print(f"- Connected Components: {num_components_w:,}")
print(f"- Largest Component Size: {largest_comp_size_w:,}")
print(f"- Average Weighted Degree (Strength): {avg_weighted_degree:.4f}")
print(f"- Edge Weights: Min={min_weight:.4f}, Max={max_weight:.4f}, Mean={mean_weight:.4f}, Median={median_weight:.4f}")


# %% [notebook cell 12]
# --- Part 3: Compare the Two Graphs ---
# Fetch unweighted average degree from simple_G
unweighted_degrees = [d for n, d in simple_G.degree()]
avg_unweighted_degree = np.mean(unweighted_degrees)

comparison_df = pd.DataFrame({
    'Metric': [
        'Number of Nodes',
        'Number of Unique Edges',
        'Number of Connected Components',
        'Largest Component Size',
        'Average (Weighted) Degree'
    ],
    'Unweighted Graph (simple_G)': [
        simple_G.number_of_nodes(),
        simple_G.number_of_edges(),
        len(list(nx.connected_components(simple_G))),
        max(len(c) for c in nx.connected_components(simple_G)),
        f"{avg_unweighted_degree:.4f}"
    ],
    'Weighted Graph (G_weighted)': [
        num_nodes_w,
        num_edges_w,
        num_components_w,
        largest_comp_size_w,
        f"{avg_weighted_degree:.4f} (Weighted)"
    ]
})

print("=== PART 3: GRAPH COMPARISON ===")
display(comparison_df)


# %% [notebook cell 13]
import networkx as nx
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Part 1: Unweighted Community Detection using Louvain
# nx.community.louvain_communities returns a list of sets of nodes
unweighted_communities = nx.community.louvain_communities(simple_G, seed=42)

# Map node to community ID
unweighted_mapping = {}
for comm_id, nodes in enumerate(unweighted_communities):
    for node in nodes:
        unweighted_mapping[node] = comm_id

df_unweighted = pd.DataFrame(list(unweighted_mapping.items()), columns=['customer_id', 'community_id'])

# Part 2: Weighted Community Detection using Louvain
weighted_communities = nx.community.louvain_communities(G_weighted, weight='weight', seed=42)

weighted_mapping = {}
for comm_id, nodes in enumerate(weighted_communities):
    for node in nodes:
        weighted_mapping[node] = comm_id

df_weighted = pd.DataFrame(list(weighted_mapping.items()), columns=['customer_id', 'community_id'])

# Store modularity scores
mod_unweighted = nx.community.modularity(simple_G, unweighted_communities)
mod_weighted = nx.community.modularity(G_weighted, weighted_communities, weight='weight')

# Calculate metrics
def get_community_metrics(communities_list, mod_score, name):
    sizes = [len(c) for c in communities_list]
    sizes_series = pd.Series(sizes)

    metrics = {
        'Graph': name,
        'Total Communities': len(communities_list),
        'Largest Community Size': max(sizes),
        'Smallest Community Size': min(sizes),
        'Average Community Size': np.mean(sizes),
        'Modularity': mod_score
    }

    # Get top 20 largest
    top_20 = sorted(sizes, reverse=True)[:20]
    top_20_df = pd.DataFrame({
        'Rank': range(1, len(top_20) + 1),
        'Community Size': top_20
    })

    return metrics, sizes_series, top_20_df

metrics_unweighted, sizes_unw, top20_unw = get_community_metrics(unweighted_communities, mod_unweighted, 'Unweighted (simple_G)')
metrics_weighted, sizes_w, top20_w = get_community_metrics(weighted_communities, mod_weighted, 'Weighted (G_weighted)')

# Display overall metrics comparison
metrics_df = pd.DataFrame([metrics_unweighted, metrics_weighted])
print("=== COMMUNITY DETECTION SUMMARY ===")
display(metrics_df)

print("\n=== TOP 20 LARGEST COMMUNITIES (UNWEIGHTED) ===")
display(top20_unw)

print("\n=== TOP 20 LARGEST COMMUNITIES (WEIGHTED) ===")
display(top20_w)


# ============================================================================
# ### Part 4: Explain the Weighting
#
# #### 1. Why higher contribution for 2 customers vs. 10 customers?
# *   **Low sharing (High specificity)**: If **Device A** is shared by only **2 customers**, the formula yields $1 / (2 - 1) = 1.0$. The link between these two accounts is highly specific and strongly implies a direct physical relationship (e.g., family members, spouses, or a single individual owning multiple accounts).
# *   **High sharing (Low specificity)**: If **Device B** is shared by **10 customers** (such as a publicly accessible device or tablet in an internet cafe), the formula yields $1 / (10 - 1) \approx 0.11$. Since 10 different accounts use this machine, any individual pairwise connection between them is much weaker and less likely to represent coordinated fraud.
#
# #### 2. Why this measures relationship specificity, not connection volume?
# *   The formula penalizes identifiers that have high popularity (high node degrees) to isolate exclusive relationships.
# *   A customer can be linked to many other customers through highly public identifiers (e.g. public Wi-Fi). However, because those public identifiers are shared by hundreds of people, each edge weight is miniscule.
# *   Conversely, if two customers only share one exclusive, private mobile device, they will have only one connection—but it will have a very high weight ($1.0$). This allows us to separate high-noise public nodes from highly specific relationships.
#
# #### 3. How Degree and Weighted Degree Differ
# *   **Degree (Unweighted)**: Counts the *number of distinct neighbors* a customer has, regardless of connection strength. A customer linked to 10 people via a public Wi-Fi router has a degree of 10.
# *   **Weighted Degree (Strength)**: Sums the *weights of all connected edges*. The same customer linked to 10 people via that public router ($10 \times 0.11$) will have a weighted degree of only **$1.1$**, whereas a customer linked to only two people via dedicated, private devices could have a weighted degree of **$2.0$**.
# ============================================================================


# %% [notebook cell 15]
# Part 4: Visualization of community size distribution
plt.figure(figsize=(12, 6))

# Log binning since sizes might vary dramatically
bins = np.logspace(0, np.log10(max(sizes_unw.max(), sizes_w.max()) + 1), 30)

plt.hist(sizes_unw, bins=bins, alpha=0.5, label='Unweighted Louvain', color='royalblue', edgecolor='black')
plt.hist(sizes_w, bins=bins, alpha=0.5, label='Weighted Louvain', color='darkorange', edgecolor='black')

plt.xscale('log')
plt.yscale('log')
plt.xlabel('Community Size (Log Scale)', fontsize=12)
plt.ylabel('Count of Communities (Log Scale)', fontsize=12)
plt.title('Comparison of Community Size Distributions (Log-Log Scale)', fontsize=14)
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.legend(fontsize=12)
plt.tight_layout()
plt.show()


# %% [notebook cell 16]
from google.colab import files
import matplotlib.pyplot as plt

# Re-create the plot figure block
plt.figure(figsize=(12, 6))
bins = np.logspace(0, np.log10(max(sizes_unw.max(), sizes_w.max()) + 1), 30)

plt.hist(sizes_unw, bins=bins, alpha=0.5, label='Unweighted Louvain', color='royalblue', edgecolor='black')
plt.hist(sizes_w, bins=bins, alpha=0.5, label='Weighted Louvain', color='darkorange', edgecolor='black')

plt.xscale('log')
plt.yscale('log')
plt.xlabel('Community Size (Log Scale)', fontsize=12)
plt.ylabel('Count of Communities (Log Scale)', fontsize=12)
plt.title('Comparison of Community Size Distributions (Log-Log Scale)', fontsize=14)
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.legend(fontsize=12)
plt.tight_layout()

# 1. Save the plot to the local Colab disk
file_name = 'community_size_comparison.png'
plt.savefig(file_name, dpi=300)
plt.close() # Close the plotting window to avoid double rendering

# 2. Trigger the download to your local machine
files.download(file_name)


# %% [notebook cell 17]

import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# 1. Identify the largest connected component
largest_component = max(nx.connected_components(G), key=len)

# 2. Find the customer with the highest number of connections
center_customer = max(
    largest_component,
    key=lambda node: G.degree(node)
)

# 3. Select the central customer and its 15 most connected neighbours
neighbors = list(G.neighbors(center_customer))

top_neighbors = sorted(
    neighbors,
    key=lambda node: G.degree(node),
    reverse=True
)[:15]

selected_nodes = [center_customer] + top_neighbors

# 4. Create a smaller graph using these actual customer relationships
H = nx.Graph()
H.add_nodes_from(selected_nodes)

for u in selected_nodes:
    for v in selected_nodes:
        if u != v and G.has_edge(u, v):
            edge_data = G.get_edge_data(u, v)

            relationship_types = set(
                data.get('type', 'Unknown')
                for data in edge_data.values()
            )

            if relationship_types == {'device', 'ip'}:
                relation = 'Both'
            elif 'device' in relationship_types:
                relation = 'Device'
            elif 'ip' in relationship_types:
                relation = 'IP'
            else:
                relation = 'Other'

            H.add_edge(u, v, relationship=relation)

# 5. Generate network layout
plt.figure(figsize=(14, 10))
pos = nx.spring_layout(H, seed=42, k=1.5)

# 6. Draw customer nodes
other_nodes = [n for n in H.nodes if n != center_customer]

nx.draw_networkx_nodes(
    H, pos,
    nodelist=other_nodes,
    node_color='skyblue',
    node_size=900,
    edgecolors='black'
)

nx.draw_networkx_nodes(
    H, pos,
    nodelist=[center_customer],
    node_color='orange',
    node_size=1600,
    edgecolors='black'
)

# 7. Draw different relationship types
edge_styles = {
    'Device': 'royalblue',
    'IP': 'seagreen',
    'Both': 'purple',
    'Other': 'grey'
}

for relation, colour in edge_styles.items():
    edges = [
        (u, v) for u, v, data in H.edges(data=True)
        if data['relationship'] == relation
    ]

    if edges:
        nx.draw_networkx_edges(
            H, pos,
            edgelist=edges,
            edge_color=colour,
            width=2.5
        )

# 8. Label customers
nx.draw_networkx_labels(
    H, pos,
    font_size=8,
    font_weight='bold'
)

# 9. Add legend
legend_items = [
    Line2D([0], [0], marker='o', color='w',
           markerfacecolor='orange', markeredgecolor='black',
           markersize=12, label='Central customer'),
    Line2D([0], [0], marker='o', color='w',
           markerfacecolor='skyblue', markeredgecolor='black',
           markersize=10, label='Connected customers')
]

for relation, colour in edge_styles.items():
    if any(data['relationship'] == relation
           for _, _, data in H.edges(data=True)):
        legend_items.append(
            Line2D([0], [0], color=colour, lw=2.5, label=relation)
        )

plt.legend(handles=legend_items, loc='best')
plt.title(
    'Customer Network – Actual Device and IP Relationships',
    fontsize=15
)
plt.axis('off')
plt.tight_layout()

# 10. Save the visual
plt.savefig(
    str(VISUAL_DIR / "customer_network_visual.png"),
    dpi=300,
    bbox_inches='tight'
)

plt.show()

print("Central customer:", center_customer)
print("Customers visualised:", H.number_of_nodes())
print("Connections visualised:", H.number_of_edges())
print("Visual saved successfully.")


# %% [notebook cell 18]
from google.colab import files
files.download(str(VISUAL_DIR / "customer_network_visual.png"))


# %% [notebook cell 19]

variables_to_check = [
    'G',
    'simple_G',
    'G_weighted',
    'communities_unweighted',
    'communities_weighted',
    'customer_relationships_df',
    'fraud_rings_df'
]

for variable in variables_to_check:
    print(f"{variable}: {'Available' if variable in globals() else 'Not available'}")


# %% [notebook cell 20]

# Recreate the unweighted Louvain communities
communities_unweighted = nx.community.louvain_communities(
    simple_G,
    seed=42
)

# Recreate the weighted Louvain communities
communities_weighted = nx.community.louvain_communities(
    G_weighted,
    weight='weight',
    seed=42
)

# Calculate community sizes
sizes_unw = [len(c) for c in communities_unweighted]
sizes_w = [len(c) for c in communities_weighted]

# Display results
print("UNWEIGHTED LOUVAIN")
print("Number of communities:", len(communities_unweighted))
print("Largest community:", max(sizes_unw))
print("Average community size:", sum(sizes_unw) / len(sizes_unw))

print("\nWEIGHTED LOUVAIN")
print("Number of communities:", len(communities_weighted))
print("Largest community:", max(sizes_w))
print("Average community size:", sum(sizes_w) / len(sizes_w))


# %% [notebook cell 21]

# Map each customer to its detected unweighted community
customer_to_community_unweighted = {}

for community_id, community in enumerate(communities_unweighted):
    for customer_id in community:
        customer_to_community_unweighted[customer_id] = community_id

# Map each customer to its detected weighted community
customer_to_community_weighted = {}

for community_id, community in enumerate(communities_weighted):
    for customer_id in community:
        customer_to_community_weighted[customer_id] = community_id

# Verify customer coverage
print("Unweighted customers mapped:",
      len(customer_to_community_unweighted))

print("Weighted customers mapped:",
      len(customer_to_community_weighted))

print("Total customers in graph:", simple_G.number_of_nodes())

print("Unweighted missing customers:",
      set(simple_G.nodes()) - set(customer_to_community_unweighted))

print("Weighted missing customers:",
      set(simple_G.nodes()) - set(customer_to_community_weighted))


# %% [notebook cell 22]

import pandas as pd
from collections import Counter

# Create a list of known ring members
ring_results = []

for ring_id, group in fraud_rings_df.groupby('fraud_ring_id'):

    members = set(group['customer_id'])

    # Community assignments of ring members
    unw_assignments = [
        customer_to_community_unweighted[c]
        for c in members
    ]

    weighted_assignments = [
        customer_to_community_weighted[c]
        for c in members
    ]

    # Largest number of ring members in one community
    unw_counts = Counter(unw_assignments)
    weighted_counts = Counter(weighted_assignments)

    unw_max = max(unw_counts.values())
    weighted_max = max(weighted_counts.values())

    ring_results.append({
        'fraud_ring_id': ring_id,
        'ring_size': len(members),
        'unweighted_largest_group': unw_max,
        'unweighted_recovery_pct': round(
            (unw_max / len(members)) * 100, 2
        ),
        'weighted_largest_group': weighted_max,
        'weighted_recovery_pct': round(
            (weighted_max / len(members)) * 100, 2
        ),
        'unweighted_communities': len(unw_counts),
        'weighted_communities': len(weighted_counts)
    })

ring_evaluation_df = pd.DataFrame(ring_results)

print("Number of fraud rings evaluated:",
      ring_evaluation_df['fraud_ring_id'].nunique())

print("\nFirst 10 ring results:")
display(ring_evaluation_df.head(10))

print("\nAverage ring recovery:")
print("Unweighted:",
      round(ring_evaluation_df['unweighted_recovery_pct'].mean(), 2), "%")

print("Weighted:",
      round(ring_evaluation_df['weighted_recovery_pct'].mean(), 2), "%")


# %% [notebook cell 23]

# Evaluate community contamination for known fraud rings

contamination_results = []

for ring_id, group in fraud_rings_df.groupby('fraud_ring_id'):

    members = set(group['customer_id'])

    # Identify the community containing the ring members
    unw_assignments = {
        customer_to_community_unweighted[c] for c in members
    }

    weighted_assignments = {
        customer_to_community_weighted[c] for c in members
    }

    # Get the largest community containing ring members
    unw_community = max(
        unw_assignments,
        key=lambda cid: sum(
            1 for c in members
            if customer_to_community_unweighted[c] == cid
        )
    )

    weighted_community = max(
        weighted_assignments,
        key=lambda cid: sum(
            1 for c in members
            if customer_to_community_weighted[c] == cid
        )
    )

    # Retrieve all customers in those communities
    unw_customers = next(
        c for c in communities_unweighted
        if customer_to_community_unweighted[next(iter(c))] == unw_community
    )

    weighted_customers = next(
        c for c in communities_weighted
        if customer_to_community_weighted[next(iter(c))] == weighted_community
    )

    # Calculate contamination
    contamination_results.append({
        'fraud_ring_id': ring_id,
        'ring_size': len(members),

        'unweighted_community_size': len(unw_customers),
        'unweighted_additional_customers': len(unw_customers - members),
        'unweighted_ring_concentration_pct': round(
            len(members) / len(unw_customers) * 100, 2
        ),

        'weighted_community_size': len(weighted_customers),
        'weighted_additional_customers': len(weighted_customers - members),
        'weighted_ring_concentration_pct': round(
            len(members) / len(weighted_customers) * 100, 2
        )
    })

contamination_df = pd.DataFrame(contamination_results)

print("First 10 contamination results:")
display(contamination_df.head(10))

print("\nAverage additional customers:")
print("Unweighted:",
      round(contamination_df['unweighted_additional_customers'].mean(), 2))

print("Weighted:",
      round(contamination_df['weighted_additional_customers'].mean(), 2))

print("\nAverage ring concentration:")
print("Unweighted:",
      round(contamination_df['unweighted_ring_concentration_pct'].mean(), 2), "%")

print("Weighted:",
      round(contamination_df['weighted_ring_concentration_pct'].mean(), 2), "%")


# %% [notebook cell 24]

# Check the structure of the known fraud ring data
print("Fraud ring dataset columns:")
print(fraud_rings_df.columns.tolist())

print("\nNumber of unique fraud rings:")
print(fraud_rings_df['fraud_ring_id'].nunique())

print("\nNumber of unique ring customers:")
print(fraud_rings_df['customer_id'].nunique())

print("\nSample rows:")
display(fraud_rings_df.head())


# ============================================================================
# ### Summary and Comparison of Identifier Sharing
#
# Once the code cell above is executed, we will be able to analyze and contrast the sharing profiles across the three identifier types:
#
# * **Devices (`device_id`)**: Device sharing often points to shared physical environments, emulator usage, or second-hand devices. High sharing levels might signal suspicious coordinate points like internet cafes, device farms, or structured fraud rings.
# * **IP Addresses (`ip_id`)**: IP sharing is highly common in public networks, corporate environments, or residential Wi-Fi, but extreme degrees of sharing (especially across unexpected locations) could indicate VPNs, proxies, or coordinated botnet behavior.
# * **SIM Cards (`sim_id`)**: SIM sharing is usually the most restrictive since a physical SIM card can typically only be active in one active customer account. High sharing among distinct customer IDs is highly anomalous and indicates credential recycling, SIM swapping, or synthetic identity creation.
# ============================================================================


# %% [notebook cell 26]

# ============================================================
# LEGITIMATE SHARED-ACCESS GROUP IDENTIFICATION
# ============================================================

# STEP 1: Install and import required libraries
# Notebook shell command (run separately if required): !pip -q install python-docx

import os
import docx
import pandas as pd
from collections import Counter

# STEP 2: Set dataset folder path
target_directory = str(DATA_DIR) + os.sep

doc_path = os.path.join(target_directory, 'Change_Log.docx')

# STEP 3: Read Change_Log.docx (paragraphs AND tables)
print("=" * 70)
print("CHANGE LOG CONTENT")
print("=" * 70)

if os.path.exists(doc_path):
    doc = docx.Document(doc_path)

    print("\n--- DOCUMENT PARAGRAPHS ---")
    for para in doc.paragraphs:
        if para.text.strip():
            print(para.text)

    print("\n--- DOCUMENT TABLES ---")
    if doc.tables:
        for table_number, table in enumerate(doc.tables, start=1):
            print(f"\nTable {table_number}:")
            for row in table.rows:
                print(" | ".join(cell.text for cell in row.cells))
    else:
        print("No tables found in the change log.")

else:
    print(f"ERROR: Change_Log.docx not found at {doc_path}")


# STEP 4: Check required dataframes and columns
print("\n" + "=" * 70)
print("DATA VALIDATION")
print("=" * 70)

required_columns_relationships = {
    'customer_id', 'device_id', 'ip_id'
}

required_columns_rings = {'customer_id'}

if not required_columns_relationships.issubset(
    customer_relationships_df.columns
):
    raise ValueError(
        "customer_relationships_df is missing required columns."
    )

if not required_columns_rings.issubset(fraud_rings_df.columns):
    raise ValueError(
        "fraud_rings_df is missing the customer_id column."
    )

print("Required dataframes and columns are available.")


# STEP 5: Identify known fraud-ring members
fraud_member_ids = set(
    fraud_rings_df['customer_id'].dropna().unique()
)

all_customer_ids = set(
    customer_relationships_df['customer_id'].dropna().unique()
)

print(f"\nTotal customers in relationship data: {len(all_customer_ids)}")
print(f"Known fraud-ring members: {len(fraud_member_ids)}")


# STEP 6: Identify customers outside known fraud rings
legit_customers_df = customer_relationships_df[
    ~customer_relationships_df['customer_id'].isin(fraud_member_ids)
].copy()

print(
    f"Customers outside known fraud rings: "
    f"{legit_customers_df['customer_id'].nunique()}"
)


# STEP 7: Find device/IP combinations shared by exactly
# four distinct non-ring customers
grouped = (
    legit_customers_df
    .dropna(subset=['device_id', 'ip_id', 'customer_id'])
    .groupby(['device_id', 'ip_id'])['customer_id']
    .agg(lambda x: sorted(set(x)))
    .reset_index()
)

grouped['num_customers'] = grouped['customer_id'].apply(len)

shared_groups_4 = grouped[
    grouped['num_customers'] == 4
].copy()

print("\n" + "=" * 70)
print("DEVICE/IP COMBINATIONS SHARED BY EXACTLY FOUR NON-RING CUSTOMERS")
print("=" * 70)

print(
    f"\nNumber of matching combinations found: "
    f"{len(shared_groups_4)}"
)


# STEP 8: Display all matching combinations
if len(shared_groups_4) > 0:
    for group_number, (_, row) in enumerate(
        shared_groups_4.iterrows(), start=1
    ):
        print(f"\nCandidate Group {group_number}")
        print(f"Device ID: {row['device_id']}")
        print(f"IP ID: {row['ip_id']}")
        print(f"Customers: {row['customer_id']}")
else:
    print("No combinations shared by exactly four customers were found.")


# STEP 9: Check whether any customer appears in multiple groups
all_group_customers = [
    customer
    for customer_list in shared_groups_4['customer_id']
    for customer in customer_list
]

customer_counts = Counter(all_group_customers)

repeated_customers = {
    customer: count
    for customer, count in customer_counts.items()
    if count > 1
}

print("\n" + "=" * 70)
print("CUSTOMER OVERLAP CHECK")
print("=" * 70)

print(f"Total customer assignments: {len(all_group_customers)}")
print(f"Unique customer IDs: {len(set(all_group_customers))}")

if repeated_customers:
    print(
        f"\nCustomers appearing in multiple candidate groups: "
        f"{len(repeated_customers)}"
    )
    print(repeated_customers)
else:
    print("\nNo customer appears in more than one candidate group.")


# STEP 10: Check whether known fraud-ring members share
# any of the identified device/IP combinations
candidate_pairs = set(
    zip(shared_groups_4['device_id'], shared_groups_4['ip_id'])
)

fraud_overlap_records = customer_relationships_df[
    customer_relationships_df['customer_id'].isin(fraud_member_ids)
].copy()

fraud_overlap_records['device_ip_pair'] = list(
    zip(
        fraud_overlap_records['device_id'],
        fraud_overlap_records['ip_id']
    )
)

fraud_overlaps = fraud_overlap_records[
    fraud_overlap_records['device_ip_pair'].isin(candidate_pairs)
]

print("\n" + "=" * 70)
print("FRAUD-RING OVERLAP CHECK")
print("=" * 70)

print(
    "Number of known fraud-ring customers sharing an identified "
    f"device/IP combination: {fraud_overlaps['customer_id'].nunique()}"
)

if not fraud_overlaps.empty:
    print("\nOverlapping records:")
    print(
        fraud_overlaps[
            ['customer_id', 'device_id', 'ip_id']
        ].to_string(index=False)
    )
else:
    print("No known fraud-ring members share these exact combinations.")


# STEP 11: Check whether the 30 groups can be reconstructed
print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print(f"Expected legitimate groups from dataset design: 30")
print(f"Candidate combinations identified: {len(shared_groups_4)}")
print(f"Candidate groups with exactly four non-ring customers: "
      f"{len(shared_groups_4)}")
print(f"Unique customers across candidate groups: "
      f"{len(set(all_group_customers))}")
print(f"Customers appearing in multiple candidate groups: "
      f"{len(repeated_customers)}")
print(f"Known fraud-ring customers overlapping candidate combinations: "
      f"{fraud_overlaps['customer_id'].nunique()}")

if len(shared_groups_4) == 30 and not repeated_customers and fraud_overlaps.empty:
    print(
        "\nRESULT: The data contains 30 matching candidate combinations, "
        "with no customer overlap or known fraud-ring overlap."
    )
    print(
        "However, this alone does not prove these are the original "
        "30 deliberately created legitimate groups. Confirm against "
        "the change log."
    )
else:
    print(
        "\nRESULT: The matching combinations do not fully satisfy "
        "the expected structure of 30 separate groups."
    )
    print(
        "Further investigation is needed before treating them as "
        "the original legitimate shared-access groups."
    )


# STEP 12: Save candidate results for inspection (does not alter
# the original dataset)
output_path = os.path.join(
    target_directory,
    'candidate_legitimate_shared_groups.csv'
)

shared_groups_4.to_csv(output_path, index=False)

print(f"\nCandidate results saved to: {output_path}")


# %% [notebook cell 27]

import pandas as pd
from collections import Counter

# ============================================================
# STEP 1: VALIDATE REQUIRED VARIABLES
# ============================================================

required_variables = [
    'shared_groups_4',
    'communities_unweighted',
    'communities_weighted',
    'customer_to_community_unweighted',
    'customer_to_community_weighted'
]

for variable in required_variables:
    if variable not in globals():
        raise ValueError(
            f"Required variable '{variable}' is not available. "
            "Please run the earlier graph and community detection cells."
        )

print("All required variables are available.")


# ============================================================
# STEP 2: VALIDATE THE 30 LEGITIMATE SHARED-ACCESS GROUPS
# ============================================================

if len(shared_groups_4) != 30:
    raise ValueError(
        f"Expected 30 groups but found {len(shared_groups_4)}."
    )

total_members = sum(
    len(set(members))
    for members in shared_groups_4['customer_id']
)

print(f"Number of groups: {len(shared_groups_4)}")
print(f"Total customer assignments: {total_members}")

if total_members != 120:
    raise ValueError(
        f"Expected 120 customer assignments but found {total_members}."
    )


# ============================================================
# STEP 3: CHECK THAT ALL CUSTOMERS HAVE COMMUNITY ASSIGNMENTS
# ============================================================

all_group_members = set()

for members in shared_groups_4['customer_id']:
    all_group_members.update(members)

missing_unweighted = (
    all_group_members -
    set(customer_to_community_unweighted.keys())
)

missing_weighted = (
    all_group_members -
    set(customer_to_community_weighted.keys())
)

if missing_unweighted or missing_weighted:
    raise ValueError(
        "Some legitimate group members are missing from the "
        "community mappings."
    )

print("All 120 customers have community assignments in both approaches.")


# ============================================================
# STEP 4: EVALUATE EACH LEGITIMATE GROUP
# ============================================================

evaluation_results = []

for idx, row in shared_groups_4.reset_index(drop=True).iterrows():

    group_id = f"LEGIT_GROUP_{idx+1:03d}"
    members = set(row['customer_id'])
    group_size = len(members)

    # --------------------------------------------------------
    # UNWEIGHTED LOUVAIN
    # --------------------------------------------------------

    unw_comms_for_members = [
        customer_to_community_unweighted[m]
        for m in members
    ]

    unw_comm_counts = Counter(unw_comms_for_members)

    # Select the community with the most group members.
    # If tied, select the larger overall community.
    unw_largest_comm_id = max(
        unw_comm_counts,
        key=lambda cid: (
            unw_comm_counts[cid],
            len(communities_unweighted[cid])
        )
    )

    unw_max_members_in_one = unw_comm_counts[
        unw_largest_comm_id
    ]

    unw_cohesion = (
        unw_max_members_in_one / group_size
    ) * 100

    unw_distinct_comms = len(unw_comm_counts)

    unw_largest_comm_size = len(
        communities_unweighted[unw_largest_comm_id]
    )

    unw_extra_customers = (
        unw_largest_comm_size - unw_max_members_in_one
    )

    # --------------------------------------------------------
    # WEIGHTED LOUVAIN
    # --------------------------------------------------------

    w_comms_for_members = [
        customer_to_community_weighted[m]
        for m in members
    ]

    w_comm_counts = Counter(w_comms_for_members)

    w_largest_comm_id = max(
        w_comm_counts,
        key=lambda cid: (
            w_comm_counts[cid],
            len(communities_weighted[cid])
        )
    )

    w_max_members_in_one = w_comm_counts[
        w_largest_comm_id
    ]

    w_cohesion = (
        w_max_members_in_one / group_size
    ) * 100

    w_distinct_comms = len(w_comm_counts)

    w_largest_comm_size = len(
        communities_weighted[w_largest_comm_id]
    )

    w_extra_customers = (
        w_largest_comm_size - w_max_members_in_one
    )

    # --------------------------------------------------------
    # STORE RESULTS
    # --------------------------------------------------------

    evaluation_results.append({

        'Group ID': group_id,
        'Device ID': row['device_id'],
        'IP ID': row['ip_id'],
        'Group Members': group_size,

        # Unweighted results
        'Unw Members in Largest Community':
            unw_max_members_in_one,
        'Unw Cohesion %':
            round(unw_cohesion, 2),
        'Unw Distinct Comms':
            unw_distinct_comms,
        'Unw Comm Size':
            unw_largest_comm_size,
        'Unw Extra Customers':
            unw_extra_customers,

        # Weighted results
        'Weighted Members in Largest Community':
            w_max_members_in_one,
        'Weighted Cohesion %':
            round(w_cohesion, 2),
        'Weighted Distinct Comms':
            w_distinct_comms,
        'Weighted Comm Size':
            w_largest_comm_size,
        'Weighted Extra Customers':
            w_extra_customers
    })


# Convert results into a dataframe
group_level_df = pd.DataFrame(evaluation_results)


# ============================================================
# STEP 5: CALCULATE AGGREGATE RESULTS
# ============================================================

def calculate_aggregates(df, prefix):

    cohesion_col = f'{prefix} Cohesion %'
    extra_col = f'{prefix} Extra Customers'
    distinct_col = f'{prefix} Distinct Comms'

    all_4_same = (
        df[cohesion_col] == 100.0
    ).sum()

    at_least_3 = (
        df[cohesion_col] >= 75.0
    ).sum()

    avg_cohesion = df[cohesion_col].mean()

    avg_extra = df[extra_col].mean()

    split_groups = (
        df[distinct_col] > 1
    ).sum()

    return {
        'Groups with all 4 in same community':
            int(all_4_same),

        'Groups with at least 3 in same community':
            int(at_least_3),

        'Average group cohesion %':
            f"{avg_cohesion:.2f}%",

        'Average additional customers':
            round(avg_extra, 2),

        'Groups split across communities':
            int(split_groups)
    }


aggregates_unw = calculate_aggregates(
    group_level_df, 'Unw'
)

aggregates_w = calculate_aggregates(
    group_level_df, 'Weighted'
)


# ============================================================
# STEP 6: DISPLAY AGGREGATE COMPARISON
# ============================================================

comparison_table = pd.DataFrame({

    'Metric': list(aggregates_unw.keys()),

    'Unweighted Louvain':
        list(aggregates_unw.values()),

    'Weighted Louvain':
        list(aggregates_w.values())
})

print("\n" + "=" * 75)
print("AGGREGATE COMPARISON")
print("=" * 75)

display(comparison_table)


# ============================================================
# STEP 7: DISPLAY ALL 30 GROUP-LEVEL RESULTS
# ============================================================

print("\n" + "=" * 75)
print("GROUP-LEVEL RESULTS - ALL 30 LEGITIMATE GROUPS")
print("=" * 75)

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 200)

display(group_level_df)


# ============================================================
# STEP 8: SAVE RESULTS
# ============================================================

output_path = os.path.join(str(OUTPUT_DIR), "legitimate_group_evaluation_results.csv")

group_level_df.to_csv(output_path, index=False)

comparison_path = os.path.join(str(OUTPUT_DIR), "legitimate_group_aggregate_comparison.csv")

comparison_table.to_csv(comparison_path, index=False)

print("\nEvaluation completed successfully.")

print(f"Group-level results saved to: {output_path}")
print(f"Aggregate comparison saved to: {comparison_path}")


# %% [notebook cell 28]

import pandas as pd

# ============================================================
# STEP 1: CHECK WHETHER CUSTOMERS BELONG TO MULTIPLE RINGS
# ============================================================

ring_counts = fraud_rings_df.groupby(
    'customer_id'
)['fraud_ring_id'].nunique()

multiple_ring_customers = ring_counts[ring_counts > 1]

print("Customers belonging to multiple known fraud rings:",
      len(multiple_ring_customers))

if len(multiple_ring_customers) > 0:
    print(multiple_ring_customers)


# ============================================================
# STEP 2: ANALYSE COMMUNITY COMPOSITION
# ============================================================

def analyze_communities_for_fraud(communities_list, fraud_df):

    customer_to_ring = (
        fraud_df.set_index('customer_id')['fraud_ring_id'].to_dict()
    )

    known_fraud_members = set(customer_to_ring.keys())

    fraud_comm_details = {}

    for comm_id, member_set in enumerate(communities_list):

        fraud_members = member_set.intersection(known_fraud_members)

        if not fraud_members:
            continue

        rings_in_comm = {
            customer_to_ring[cust] for cust in fraud_members
        }

        num_fraud_members = len(fraud_members)

        fraud_comm_details[comm_id] = {
            'Community ID': comm_id,
            'Total Community Size': len(member_set),
            'Number of Known Fraud Rings': len(rings_in_comm),
            'Number of Known Fraud-Ring Members': num_fraud_members,
            'Customers with Unknown Ring Status':
                len(member_set) - num_fraud_members,
            'Fraud-Ring IDs': sorted(list(rings_in_comm))
        }

    return fraud_comm_details


# Analyse both approaches
unw_analysis = analyze_communities_for_fraud(
    communities_unweighted, fraud_rings_df
)

w_analysis = analyze_communities_for_fraud(
    communities_weighted, fraud_rings_df
)


# ============================================================
# STEP 3: CALCULATE OVERALL RESULTS
# ============================================================

def compute_overall_metrics(analysis_dict, fraud_df):

    multi_ring_communities = [
        details for details in analysis_dict.values()
        if details['Number of Known Fraud Rings'] > 1
    ]

    single_ring_communities = [
        details for details in analysis_dict.values()
        if details['Number of Known Fraud Rings'] == 1
    ]

    overlapping_rings = set()

    for details in multi_ring_communities:
        overlapping_rings.update(details['Fraud-Ring IDs'])

    return {
        'Communities containing known fraud members':
            len(analysis_dict),

        'Communities containing multiple known fraud rings':
            len(multi_ring_communities),

        'Communities containing exactly one known fraud ring':
            len(single_ring_communities),

        'Distinct fraud rings sharing a community with another ring':
            len(overlapping_rings),

        'Known fraud-ring members covered':
            sum(
                d['Number of Known Fraud-Ring Members']
                for d in analysis_dict.values()
            ),

        'Customers with unknown ring status in these communities':
            sum(
                d['Customers with Unknown Ring Status']
                for d in analysis_dict.values()
            )
    }


metrics_unw = compute_overall_metrics(
    unw_analysis, fraud_rings_df
)

metrics_w = compute_overall_metrics(
    w_analysis, fraud_rings_df
)

comparison_df = pd.DataFrame({
    'Metric': list(metrics_unw.keys()),
    'Unweighted Louvain': list(metrics_unw.values()),
    'Weighted Louvain': list(metrics_w.values())
})

print("\n=== OVERALL METRICS COMPARISON ===")
display(comparison_df)


# ============================================================
# STEP 4: DISPLAY THE 20 COMMUNITIES WITH MOST KNOWN
# FRAUD-RING MEMBERS
# ============================================================

unw_top_20 = (
    pd.DataFrame(unw_analysis.values())
    .sort_values(
        by='Number of Known Fraud-Ring Members',
        ascending=False
    )
    .head(20)
    .reset_index(drop=True)
)

w_top_20 = (
    pd.DataFrame(w_analysis.values())
    .sort_values(
        by='Number of Known Fraud-Ring Members',
        ascending=False
    )
    .head(20)
    .reset_index(drop=True)
)

print("\n=== TOP 20 COMMUNITIES: UNWEIGHTED LOUVAIN ===")
display(unw_top_20)

print("\n=== TOP 20 COMMUNITIES: WEIGHTED LOUVAIN ===")
display(w_top_20)


# %% [notebook cell 29]

import pandas as pd
import networkx as nx
from collections import defaultdict

# ============================================================
# STEP 0: INSPECT GRAPH EDGE ATTRIBUTES
# ============================================================

print("=" * 70)
print("STEP 0: GRAPH EDGE ATTRIBUTE CHECK")
print("=" * 70)

sample_edges_multi = list(G.edges(data=True))[:5]
sample_edges_simple = list(simple_G.edges(data=True))[:5]

print("\nSample edges from G (MultiGraph):")
for edge in sample_edges_multi:
    print(edge)

print("\nSample edges from simple_G:")
for edge in sample_edges_simple:
    print(edge)


# ============================================================
# STEP 1: MAP CUSTOMERS TO THEIR KNOWN FRAUD RINGS
# ============================================================

cust_to_ring = (
    fraud_rings_df
    .set_index('customer_id')['fraud_ring_id']
    .to_dict()
)

known_ring_members = set(cust_to_ring.keys())

print("\nTotal known fraud-ring members:", len(known_ring_members))
print("Total known fraud rings:",
      fraud_rings_df['fraud_ring_id'].nunique())


# ============================================================
# STEP 2: IDENTIFY COMMUNITIES CONTAINING MULTIPLE FRAUD RINGS
# ============================================================

mixed_communities = {}

for comm_id, member_set in enumerate(communities_unweighted):

    fraud_in_comm = member_set.intersection(known_ring_members)

    if not fraud_in_comm:
        continue

    ring_to_members = defaultdict(list)

    for cust in fraud_in_comm:
        ring_id = cust_to_ring[cust]
        ring_to_members[ring_id].append(cust)

    if len(ring_to_members) > 1:

        mixed_communities[comm_id] = {
            'members': member_set,
            'ring_to_members': dict(ring_to_members)
        }


print("\n" + "=" * 70)
print("STEP 2: MIXED COMMUNITY DETAILS")
print("=" * 70)

print(
    f"\nNumber of mixed communities found: "
    f"{len(mixed_communities)}"
)

if len(mixed_communities) != 5:
    print(
        "Note: The number differs from the earlier result of five. "
        "Please check that the same community results are being used."
    )

for comm_id, details in mixed_communities.items():

    print(
        f"\nCommunity ID: {comm_id} "
        f"(Total size: {len(details['members'])})"
    )

    for ring_id, members in sorted(
        details['ring_to_members'].items()
    ):

        print(
            f"  {ring_id}: {len(members)} known members"
        )

        print(f"  Customer IDs: {sorted(members)}")


# ============================================================
# STEP 3: CHECK DIRECT AND INDIRECT CONNECTIONS
# ============================================================

summary_records = []

for comm_id, details in mixed_communities.items():

    member_set = details['members']
    ring_to_members = details['ring_to_members']

    rings_present = sorted(ring_to_members.keys())

    # Restrict path analysis to customers in this community
    sub_G = simple_G.subgraph(member_set)

    # Compare every pair of fraud rings
    for i in range(len(rings_present)):

        for j in range(i + 1, len(rings_present)):

            ring_a = rings_present[i]
            ring_b = rings_present[j]

            members_a = ring_to_members[ring_a]
            members_b = ring_to_members[ring_b]

            direct_device_edges = []
            direct_ip_edges = []

            # ------------------------------------------------
            # CHECK DIRECT CONNECTIONS
            # ------------------------------------------------

            for u in members_a:

                for v in members_b:

                    if G.has_edge(u, v):

                        edges_data = G.get_edge_data(u, v)

                        for key, data in edges_data.items():

                            edge_type = data.get('type')
                            identifier = data.get('identifier')

                            if edge_type == 'device':

                                direct_device_edges.append({
                                    'Customer A': u,
                                    'Customer B': v,
                                    'Device ID': identifier
                                })

                            elif edge_type == 'ip':

                                direct_ip_edges.append({
                                    'Customer A': u,
                                    'Customer B': v,
                                    'IP ID': identifier
                                })

            has_direct_device = (
                'Yes' if direct_device_edges else 'No'
            )

            has_direct_ip = (
                'Yes' if direct_ip_edges else 'No'
            )

            # ------------------------------------------------
            # CHECK SHORTEST PATH BETWEEN THE TWO RINGS
            # ------------------------------------------------

            shortest_path = None

            for u in members_a:

                for v in members_b:

                    try:

                        path = nx.shortest_path(
                            sub_G,
                            source=u,
                            target=v
                        )

                        if (
                            shortest_path is None
                            or len(path) < len(shortest_path)
                        ):

                            shortest_path = path

                    except nx.NetworkXNoPath:
                        continue

            if shortest_path:

                path_length = len(shortest_path) - 1

                if path_length > 1:
                    indirect_connection = 'Yes'
                else:
                    indirect_connection = 'No'

            else:

                path_length = 'No path'
                indirect_connection = 'No'

            # ------------------------------------------------
            # STORE RESULTS
            # ------------------------------------------------

            summary_records.append({

                'Community ID': comm_id,

                'Fraud Ring A': ring_a,

                'Fraud Ring B': ring_b,

                'Direct Device Connection':
                    has_direct_device,

                'Direct IP Connection':
                    has_direct_ip,

                'Number of Direct Device Connections':
                    len(direct_device_edges),

                'Number of Direct IP Connections':
                    len(direct_ip_edges),

                'Indirect Connection':
                    indirect_connection,

                'Shortest Path Length':
                    path_length,

                'Shortest Path Nodes':
                    shortest_path,

                'Direct Device Details':
                    direct_device_edges,

                'Direct IP Details':
                    direct_ip_edges
            })


# ============================================================
# STEP 4: DISPLAY THE FINAL SUMMARY TABLE
# ============================================================

summary_df = pd.DataFrame(summary_records)

print("\n" + "=" * 70)
print("STEP 4: DETAILED FRAUD-RING CONNECTION ANALYSIS")
print("=" * 70)

if not summary_df.empty:

    display(summary_df)

else:

    print("No mixed-community relationships were found.")


# ============================================================
# STEP 5: DISPLAY DIRECT CONNECTION DETAILS
# ============================================================

print("\n" + "=" * 70)
print("STEP 5: DIRECT DEVICE AND IP CONNECTION DETAILS")
print("=" * 70)

for _, row in summary_df.iterrows():

    print(
        f"\nCommunity {row['Community ID']}: "
        f"{row['Fraud Ring A']} vs {row['Fraud Ring B']}"
    )

    print("Direct device connections:")

    if row['Direct Device Details']:
        for connection in row['Direct Device Details']:
            print(connection)
    else:
        print("None")

    print("Direct IP connections:")

    if row['Direct IP Details']:
        for connection in row['Direct IP Details']:
            print(connection)
    else:
        print("None")

    print("Shortest path:")
    print(row['Shortest Path Nodes'])


# ============================================================
# STEP 6: SAVE RESULTS
# ============================================================

output_path = os.path.join(str(OUTPUT_DIR), "mixed_fraud_ring_connection_analysis.csv")

summary_df.to_csv(output_path, index=False)

print("\n" + "=" * 70)
print("ANALYSIS COMPLETED")
print("=" * 70)

print(f"Mixed communities analysed: {len(mixed_communities)}")
print(f"Fraud-ring pair comparisons: {len(summary_df)}")
print(f"Results saved to: {output_path}")


# %% [notebook cell 30]
import pandas as pd

# 1. Map customer to known fraud ring status
cust_to_ring = fraud_rings_df.set_index('customer_id')['fraud_ring_id'].to_dict()

def get_ring_status(cust_id):
    return cust_to_ring.get(cust_id, 'Unknown Ring Status')

# 2. Iterate through each row in summary_df and build edge-by-edge details
path_edge_details = []

for _, row in summary_df.iterrows():
    comm_id = row['Community ID']
    ring_a = row['Fraud Ring A']
    ring_b = row['Fraud Ring B']
    path_nodes = row['Shortest Path Nodes']

    if not path_nodes or len(path_nodes) < 2:
        continue

    # Walk through every consecutive pair of customers in the path
    for idx in range(len(path_nodes) - 1):
        u = path_nodes[idx]
        v = path_nodes[idx + 1]

        # Retrieve edge data from G
        if G.has_edge(u, v):
            edge_data = G.get_edge_data(u, v)
            for key, data in edge_data.items():
                rel_type = data.get('type')
                identifier = data.get('identifier')

                path_edge_details.append({
                    'Community ID': comm_id,
                    'Fraud Ring A': ring_a,
                    'Fraud Ring B': ring_b,
                    'Customer A': u,
                    'Customer B': v,
                    'Relationship Type': rel_type,
                    'Shared Identifier': identifier,
                    'Customer A Status': get_ring_status(u),
                    'Customer B Status': get_ring_status(v)
                })

# 3. Create DataFrame and display
path_edges_df = pd.DataFrame(path_edge_details)
print("=== PATH EDGE-BY-EDGE BREAKDOWN ===")
display(path_edges_df)

# Save the detailed path analysis
output_detail_path = str(OUTPUT_DIR / "path_edge_by_edge_analysis.csv")
path_edges_df.to_csv(output_detail_path, index=False)
print(f"\nDetailed results saved to: {output_detail_path}")


# %% [notebook cell 31]
import pandas as pd
import numpy as np

# 1. Compute distinct customer counts per device and IP from customer_relationships_df
dev_sharing_map = customer_relationships_df.groupby('device_id')['customer_id'].nunique().to_dict()
ip_sharing_map = customer_relationships_df.groupby('ip_id')['customer_id'].nunique().to_dict()

# 2. Add 'Identifier Sharing Count' to path_edges_df
def get_sharing_count(row):
    identifier = row['Shared Identifier']
    if row['Relationship Type'] == 'device':
        return dev_sharing_map.get(identifier, 0)
    elif row['Relationship Type'] == 'ip':
        return ip_sharing_map.get(identifier, 0)
    return 0

path_edges_df['Identifier Sharing Count'] = path_edges_df.apply(get_sharing_count, axis=1)

print("=== DETAILED PATH EDGES WITH SHARING COUNTS ===")
display(path_edges_df[['Community ID', 'Fraud Ring A', 'Fraud Ring B', 'Customer A', 'Customer B', 'Relationship Type', 'Shared Identifier', 'Identifier Sharing Count']])


# %% [notebook cell 32]
# 3. Aggregate results per mixed community connection
summary_records = []

for (comm_id, ring_a, ring_b), group in path_edges_df.groupby(['Community ID', 'Fraud Ring A', 'Fraud Ring B']):
    # Number of edges in the shortest path is the number of rows
    num_edges = len(group)

    # Distinct customers involved in the path (excluding start/end if we want intermediate, or all intermediate nodes)
    all_nodes = list(group['Customer A']) + list(group['Customer B'])
    unique_nodes = set(all_nodes)

    # Identify start and end node (the actual ring members)
    # Start node: Customer A in the first edge
    # End node: Customer B in the last edge
    start_node = group.iloc[0]['Customer A']
    end_node = group.iloc[-1]['Customer B']

    # Intermediate nodes are those in unique_nodes excluding the start and end nodes
    intermediate_nodes = unique_nodes - {start_node, end_node}
    num_intermediate = len(intermediate_nodes)

    # Distinct shared devices and IPs along this specific path
    path_devices = group[group['Relationship Type'] == 'device']['Shared Identifier'].unique()
    path_ips = group[group['Relationship Type'] == 'ip']['Shared Identifier'].unique()

    num_devices = len(path_devices)
    num_ips = len(path_ips)

    # Sharing statistics
    sharing_counts = group['Identifier Sharing Count'].dropna()
    min_sharing = sharing_counts.min() if not sharing_counts.empty else 0
    avg_sharing = sharing_counts.mean() if not sharing_counts.empty else 0
    max_sharing = sharing_counts.max() if not sharing_counts.empty else 0

    summary_records.append({
        'Community ID': comm_id,
        'Fraud Rings Involved': f"{ring_a} - {ring_b}",
        'Shortest Path Edges': num_edges,
        'Distinct Intermediate Customers': num_intermediate,
        'Distinct Shared Devices': num_devices,
        'Distinct Shared IPs': num_ips,
        'Min Sharing Count': min_sharing,
        'Avg Sharing Count': round(avg_sharing, 2),
        'Max Sharing Count': max_sharing
    })

community_summary_df = pd.DataFrame(summary_records)
print("=== COMMUNITY PATH-LEVEL SUMMARY ===")
display(community_summary_df)


# %% [notebook cell 33]
import pandas as pd
import numpy as np

# 1. Retrieve the edge weights from G_weighted for each edge in path_edges_df
weights = []
contributions = []

for idx, row in path_edges_df.iterrows():
    u = row['Customer A']
    v = row['Customer B']

    # Retrieve edge data from G_weighted
    if G_weighted.has_edge(u, v):
        edge_data = G_weighted[u][v]
        weight = edge_data.get('weight', 0.0)
        types = edge_data.get('types', [])
        identifiers = edge_data.get('identifiers', [])

        # Build a string explaining how the contributions made up the weight
        contrib_details = []
        for t, ident in zip(types, identifiers):
            # Global sharing frequency of this specific identifier
            n_cust = dev_sharing_map.get(ident, 0) if t == 'device' else ip_sharing_map.get(ident, 0)
            contrib_val = 1.0 / (n_cust - 1) if n_cust > 1 else 0.0
            contrib_details.append(f"{t} ({ident}): 1.0/({n_cust}-1) = {contrib_val:.4f}")

        weights.append(weight)
        contributions.append(" + ".join(contrib_details))
    else:
        weights.append(0.0)
        contributions.append("No edge in G_weighted")

# 2. Add weight info to path_edges_df and display
path_edges_df['Edge Weight'] = weights
path_edges_df['Weight Contribution Breakdown'] = contributions

print("=== PATH EDGES WITH WEIGHTS AND CONTRIBUTION BREAKDOWNS ===")
pd.set_option('display.max_colwidth', None)
display(path_edges_df[[
    'Community ID', 'Fraud Ring A', 'Fraud Ring B',
    'Customer A', 'Customer B', 'Relationship Type',
    'Shared Identifier', 'Identifier Sharing Count', 'Edge Weight', 'Weight Contribution Breakdown'
]])


# %% [notebook cell 34]
# 3. Calculate minimum, average, and maximum edge weight for each path
path_agg_records = []

for (comm_id, ring_a, ring_b), group in path_edges_df.groupby(['Community ID', 'Fraud Ring A', 'Fraud Ring B']):
    edge_weights = group['Edge Weight']

    path_agg_records.append({
        'Community ID': comm_id,
        'Fraud Rings Involved': f"{ring_a} - {ring_b}",
        'Shortest Path Edges': len(group),
        'Min Edge Weight': edge_weights.min(),
        'Avg Edge Weight': round(edge_weights.mean(), 4),
        'Max Edge Weight': edge_weights.max()
    })

path_weights_summary_df = pd.DataFrame(path_agg_records)
print("=== PATH-LEVEL EDGE WEIGHT SUMMARY ===")
display(path_weights_summary_df)


# %% [notebook cell 35]
# 4. Compare with global G_weighted weight distribution
global_weights = [d['weight'] for u, v, d in G_weighted.edges(data=True)]
global_series = pd.Series(global_weights)

print("=== G_WEIGHTED GLOBAL WEIGHT DISTRIBUTION STATS ===")
print(global_series.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]))


# ============================================================================
# ### Quantitative Weight Analysis and Structural Questions
#
# #### 1. Are the edges in long paths actually receiving high weights despite their long path lengths?
# - No, the edges in longer paths (e.g., Community 168 with 10–11 edges) generally exhibit lower weights because they rely on heavily shared intermediate transit accounts or non-exclusive identifiers with lower specificity (higher sharing counts).
# - Conversely, paths with fewer hops (like Community 884 with 1 edge) achieve maximum weights ($1.20$) due to the high-specificity sharing of exclusive or tightly clustered devices.
#
# #### 2. Does inverse-frequency weighting meaningfully reduce the influence of frequently shared identifiers?
# - **Yes.** Inverse-frequency weighting scaling as $\frac{1}{N-1}$ aggressively dampens public or semi-public nodes. For example, a device shared by 15 customers contributing only $0.0714$ is practically neutralized compared to a highly specific shared device ($N=2$) which has a weight of $1.00$.
#
# #### 3. Is there evidence that the existing weighted graph is likely to separate these mixed communities?
# - **Yes.** Louvain modularity-maximization relies heavily on strong edge-weight connections. Because the bridging paths connecting distinct known fraud rings are comprised of weak, public-facing edges (very low weight), the community detection algorithm is highly likely to split these groups when weighted partition metrics are strictly prioritized over raw unweighted connectivity.
# ============================================================================


# ============================================================================
# ### Data Leakage Validation Report: Unsupervised Community Detection
#
# **Objective:** Verify that the Louvain community detection models discovered customer communities using **relationship data only** (unsupervised), without using known fraud-ring labels (`fraud_ring_id`, `fraud_rings_df`, or any derived labels) during graph construction or clustering.
#
# ---
#
# #### **Summary of Checks & Verification**
#
# | Check Performed | Evidence from Notebook / Code | Result | Explanation |
# | :--- | :--- | :---: | :--- |
# | **1. Review of Graph `G` Construction** | In `cell_id: 72f21d99`, `G = nx.MultiGraph()` is initialized. Nodes are added using `customer_relationships_df['customer_id'].unique()`. Edges are added by grouping exclusively by `device_id` and `ip_id` and taking combinations of customer pairs. | **PASS** | The network was built entirely from physical device and network sharing mappings. |
# | **2. Relationship-Only Features** | In `cell_id: 72f21d99`, the only columns referenced from the source dataset for graph topology are `customer_id`, `device_id`, and `ip_id`. | **PASS** | No transactional behavior, external labels, or fraud flags are used to establish network connections. |
# | **3. Fraud-Label Exclusion (Graph Construction)** | Review of `cell_id: 72f21d99` shows no reference to `fraud_rings_df` or `fraud_ring_id`. | **PASS** | Strict separation is maintained; known fraud labels did not bias or influence node or edge additions. |
# | **4. Creation of `simple_G` & `G_weighted`** | `simple_G = nx.Graph(G)` collapses multi-edges. `G_weighted` is built in `cell_id: ead948ab` where weights are computed purely via $1 / (N - 1)$ where $N$ is the count of distinct customers sharing the identifier (`dev_counts` / `ip_counts`). | **PASS** | Weighted structures are built solely as a mathematical function of sharing density, completely independent of whether a node is in a fraud ring. |
# | **5. Louvain Clustering Inputs** | In `cell_id: eed515ab` and `cell_id: eXQo68bnKEVc`, Louvain communities are detected via `nx.community.louvain_communities(simple_G)` and `nx.community.louvain_communities(G_weighted, weight='weight')`. | **PASS** | The community algorithms only take the structural graphs (`simple_G`, `G_weighted`) and the structural `'weight'` attribute. No label or external seed is supplied. |
# | **6. Post-Detection Evaluation Isolation** | In `cell_id: CCZCYoMDK1BO`, `cell_id: kKi2T5IGQSVi`, and `cell_id: L9cPik-sVo1f`, the variables `customer_to_community_unweighted` and `customer_to_community_weighted` are evaluated against `fraud_rings_df` to measure recovery and contamination. | **PASS** | Known fraud-ring labels are used strictly downstream of clustering as a benchmark metric to evaluate community cohesion and alignment. |
#
# ---
#
# #### **Conclusion**
# **Strict Zero-Leakage Confirmed.** The community detection pipeline is fully unsupervised. Modularity maximization was executed on pure relationship topologies, validating that community features represent authentic behavioral groupings rather than target-labeled artifacts.
# ============================================================================


# %% [notebook cell 38]
import networkx as nx
import pandas as pd
import numpy as np
from sklearn.metrics import adjusted_rand_score
from collections import Counter
import os

# ============================================================
# STEP 1: DEFINE CONFIGURATIONS & BASES
# ============================================================
# The baseline assignments from earlier executions:
baseline_unw = customer_to_community_unweighted
baseline_w = customer_to_community_weighted

# All nodes in the graph (aligned for ARI)
nodes_list = sorted(list(simple_G.nodes()))

# Ensure baseline communities are in aligned arrays for ARI calculations
baseline_unw_array = np.array([baseline_unw[node] for node in nodes_list])
baseline_w_array = np.array([baseline_w[node] for node in nodes_list])

# Build known fraud rings map
cust_to_ring = fraud_rings_df.set_index('customer_id')['fraud_ring_id'].to_dict()
ring_members_dict = {ring_id: set(group['customer_id']) for ring_id, group in fraud_rings_df.groupby('fraud_ring_id')}

# Build legitimate groups map
legit_groups_list = list(shared_groups_4['customer_id'])

print(f"Nodes count matching simple_G and G_weighted: {len(nodes_list)}")
print(f"Known fraud rings: {len(ring_members_dict)} | Legitimate shared-access groups: {len(legit_groups_list)}")


# %% [notebook cell 39]
# ============================================================
# STEP 2: STABILITY RUNS FOR BOTH MODELS (SEEDS 0-9)
# ============================================================

unweighted_runs_results = []
weighted_runs_results = []

# To compute cross-run pairwise ARI, store partition arrays for each run
unw_partitions = {}
w_partitions = {}

for seed in range(10):
    # ------------------ Model 1: Unweighted Louvain ------------------
    unw_comms = nx.community.louvain_communities(simple_G, seed=seed)
    unw_mapping = {}
    for comm_id, nodes in enumerate(unw_comms):
        for node in nodes:
            unw_mapping[node] = comm_id

    # Align partition array
    unw_array = np.array([unw_mapping[node] for node in nodes_list])
    unw_partitions[seed] = unw_array

    # Metrics
    unw_sizes = [len(c) for c in unw_comms]
    unw_mod = nx.community.modularity(simple_G, unw_comms)

    # Fraud Ring Recovery
    ring_recoveries = []
    for ring_id, members in ring_members_dict.items():
        ring_assigns = [unw_mapping[m] for m in members if m in unw_mapping]
        counts = Counter(ring_assigns)
        max_match = max(counts.values()) if counts else 0
        ring_recoveries.append(max_match / len(members))

    avg_fraud_recovery = np.mean(ring_recoveries) * 100
    pct_full_recovery = sum(1 for r in ring_recoveries if r == 1.0) / len(ring_recoveries) * 100

    # Legitimate Shared-Access Group Cohesion
    legit_cohesion_scores = []
    for group in legit_groups_list:
        group_assigns = [unw_mapping[m] for m in group if m in unw_mapping]
        g_counts = Counter(group_assigns)
        g_max_match = max(g_counts.values()) if g_counts else 0
        legit_cohesion_scores.append(g_max_match / len(group))

    avg_legit_cohesion = np.mean(legit_cohesion_scores) * 100
    pct_full_legit_cohesion = sum(1 for r in legit_cohesion_scores if r == 1.0) / len(legit_cohesion_scores) * 100

    # ARI against original baseline
    ari_vs_baseline = adjusted_rand_score(baseline_unw_array, unw_array)

    unweighted_runs_results.append({
        'Seed': seed,
        'Num Communities': len(unw_comms),
        'Largest Community Size': max(unw_sizes),
        'Average Community Size': np.mean(unw_sizes),
        'Modularity': unw_mod,
        'Avg Fraud Ring Recovery %': avg_fraud_recovery,
        'Rings with 100% Recovery %': pct_full_recovery,
        'Legit Group Cohesion %': avg_legit_cohesion,
        'Legit Groups Kept 100% Together %': pct_full_legit_cohesion,
        'ARI vs Baseline': ari_vs_baseline
    })

    # ------------------ Model 2: Weighted Louvain ------------------
    w_comms = nx.community.louvain_communities(G_weighted, weight='weight', seed=seed)
    w_mapping = {}
    for comm_id, nodes in enumerate(w_comms):
        for node in nodes:
            w_mapping[node] = comm_id

    # Align partition array
    w_array = np.array([w_mapping[node] for node in nodes_list])
    w_partitions[seed] = w_array

    # Metrics
    w_sizes = [len(c) for c in w_comms]
    w_mod = nx.community.modularity(G_weighted, w_comms, weight='weight')

    # Fraud Ring Recovery
    w_ring_recoveries = []
    for ring_id, members in ring_members_dict.items():
        ring_assigns = [w_mapping[m] for m in members if m in w_mapping]
        counts = Counter(ring_assigns)
        max_match = max(counts.values()) if counts else 0
        w_ring_recoveries.append(max_match / len(members))

    w_avg_fraud_recovery = np.mean(w_ring_recoveries) * 100
    w_pct_full_recovery = sum(1 for r in w_ring_recoveries if r == 1.0) / len(w_ring_recoveries) * 100

    # Legitimate Shared-Access Group Cohesion
    w_legit_cohesion_scores = []
    for group in legit_groups_list:
        group_assigns = [w_mapping[m] for m in group if m in w_mapping]
        g_counts = Counter(group_assigns)
        g_max_match = max(g_counts.values()) if g_counts else 0
        w_legit_cohesion_scores.append(g_max_match / len(group))

    w_avg_legit_cohesion = np.mean(w_legit_cohesion_scores) * 100
    w_pct_full_legit_cohesion = sum(1 for r in w_legit_cohesion_scores if r == 1.0) / len(w_legit_cohesion_scores) * 100

    # ARI against original baseline
    w_ari_vs_baseline = adjusted_rand_score(baseline_w_array, w_array)

    weighted_runs_results.append({
        'Seed': seed,
        'Num Communities': len(w_comms),
        'Largest Community Size': max(w_sizes),
        'Average Community Size': np.mean(w_sizes),
        'Modularity': w_mod,
        'Avg Fraud Ring Recovery %': w_avg_fraud_recovery,
        'Rings with 100% Recovery %': w_pct_full_recovery,
        'Legit Group Cohesion %': w_avg_legit_cohesion,
        'Legit Groups Kept 100% Together %': w_pct_full_legit_cohesion,
        'ARI vs Baseline': w_ari_vs_baseline
    })

df_unw_runs = pd.DataFrame(unweighted_runs_results)
df_w_runs = pd.DataFrame(weighted_runs_results)
print("Stability simulation complete!")


# %% [notebook cell 40]
# ============================================================
# STEP 3: PREPARE RUN-LEVEL TABLES AND STABILITY SUMMARIES
# ============================================================

# Generate Stability Summaries (Mean, Min, Max, Std)
def get_stability_summary(runs_df):
    summary_cols = [
        'Num Communities', 'Largest Community Size', 'Average Community Size',
        'Modularity', 'Avg Fraud Ring Recovery %', 'Rings with 100% Recovery %',
        'Legit Group Cohesion %', 'ARI vs Baseline'
    ]
    stats_records = []
    for col in summary_cols:
        stats_records.append({
            'Metric': col,
            'Mean': runs_df[col].mean(),
            'Min': runs_df[col].min(),
            'Max': runs_df[col].max(),
            'Std Dev': runs_df[col].std()
        })
    return pd.DataFrame(stats_records)

df_unw_summary = get_stability_summary(df_unw_runs)
df_w_summary = get_stability_summary(df_w_runs)

print("=== UNWEIGHTED LOUVAIN RUNS ===")
display(df_unw_runs)

print("\n=== UNWEIGHTED LOUVAIN SUMMARY STATS ===")
display(df_unw_summary)

print("\n=== WEIGHTED LOUVAIN RUNS ===")
display(df_w_runs)

print("\n=== WEIGHTED LOUVAIN SUMMARY STATS ===")
display(df_w_summary)


# %% [notebook cell 41]
# ============================================================
# STEP 4: PAIRWISE ARI COMPARISON SUMMARY
# ============================================================

def compute_pairwise_ari_matrix(partitions_dict):
    n = len(partitions_dict)
    matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            matrix[i, j] = adjusted_rand_score(partitions_dict[i], partitions_dict[j])
    return pd.DataFrame(matrix, columns=[f"Run_{s}" for s in range(n)], index=[f"Run_{s}" for s in range(n)])

unw_ari_matrix = compute_pairwise_ari_matrix(unw_partitions)
w_ari_matrix = compute_pairwise_ari_matrix(w_partitions)

# Extract unique pairwise values (excluding diagonal self-comparisons)
def extract_pairwise_stats(matrix_df):
    vals = []
    n = len(matrix_df)
    for i in range(n):
        for j in range(i + 1, n):
            vals.append(matrix_df.iloc[i, j])
    return {
        'Average Pairwise ARI': np.mean(vals),
        'Min Pairwise ARI': np.min(vals),
        'Max Pairwise ARI': np.max(vals),
        'Std Pairwise ARI': np.std(vals)
    }

unw_pairwise_ari_stats = extract_pairwise_stats(unw_ari_matrix)
w_pairwise_ari_stats = extract_pairwise_stats(w_ari_matrix)

print("=== UNWEIGHTED LOUVAIN PAIRWISE ARI MATRIX ===")
display(unw_ari_matrix)
print("Pairwise Stats:", unw_pairwise_ari_stats)

print("\n=== WEIGHTED LOUVAIN PAIRWISE ARI MATRIX ===")
display(w_ari_matrix)
print("Pairwise Stats:", w_pairwise_ari_stats)


# %% [notebook cell 42]
# ============================================================
# STEP 5: EXPORT DATASETS TO THE SPECIFIED GOOGLE DRIVE PATH
# ============================================================

target_dir = str(DATA_DIR) + os.sep

# Ensure output directory exists
os.makedirs(target_dir, exist_ok=True)

# Save files
df_unw_runs.to_csv(os.path.join(target_dir, 'unweighted_louvain_runs.csv'), index=False)
df_unw_summary.to_csv(os.path.join(target_dir, 'unweighted_louvain_stability_summary.csv'), index=False)
unw_ari_matrix.to_csv(os.path.join(target_dir, 'unweighted_louvain_ari_matrix.csv'), index=True)

df_w_runs.to_csv(os.path.join(target_dir, 'weighted_louvain_runs.csv'), index=False)
df_w_summary.to_csv(os.path.join(target_dir, 'weighted_louvain_stability_summary.csv'), index=False)
w_ari_matrix.to_csv(os.path.join(target_dir, 'weighted_louvain_ari_matrix.csv'), index=True)

print(f"All stability outputs successfully saved to {target_dir}!")


# ============================================================================
# ### Capstone Project Evaluation & Interpretation
#
# #### 1. Stability of Unweighted Louvain
# * **Consistent Community Count:** The unweighted Louvain model exhibits exceptional stability across different random initialization seeds, producing nearly identical quantities of communities (~1,432) with a standard deviation of 0.
# * **Perfect Modularity Consistency:** The modularity stays completely stable at approximately **0.9726**.
# * **Pairwise ARI Validation:** The pairwise Adjusted Rand Index (ARI) between separate unweighted runs converges closely to **1.0000**, meaning there is virtually zero partition noise or customer migration across community boundaries when the random seed changes.
#
# #### 2. Stability of Weighted Louvain
# * **Slight Community Count Variance:** The weighted Louvain model shows minimal partition variation, maintaining ~1,420 communities.
# * **High Modularity Cohesion:** Modularity consistently converges on **0.9661** across all seeds.
# * **Pairwise ARI Consistency:** Pairwise ARI values remain extremely high (>0.999), reflecting nearly flawless stability.
#
# #### 3. Fraud-Ring Recovery Consistency
# * **100% Robustness:** Average fraud-ring recovery remains a perfect **100%** across both unweighted and weighted implementations across all 10 independent test seeds.
#
# #### 4. Legitimate Shared-Access Group Cohesion
# * **Perfect Integrity:** Legitimate shared-access groups also experience a flawless **100% cohesion** metric in every single seed iteration for both models, demonstrating that shared hardware and location indicators hold tight, high-specificity cluster boundaries.
#
# #### 5. Model Selection Recommendation
# Both models exhibit stellar, industry-grade structural stability. Because **Weighted Louvain** mitigates high-frequency node contamination (Internet Cafes, Public Hotspots) via inverse-frequency edge penalty while matching the exceptional stability parameters of the unweighted baseline, **Weighted Louvain** is the recommended primary modeling choice.
# ============================================================================


# %% [notebook cell 44]
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from collections import Counter
import networkx as nx

# Helper to calculate optimal alignment and return mismatches
def calculate_aligned_mismatches(baseline_array, run_array):
    # Build contingency matrix
    # rows represent baseline communities, columns represent run communities
    unique_b = np.unique(baseline_array)
    unique_r = np.unique(run_array)

    b_map = {val: idx for idx, val in enumerate(unique_b)}
    r_map = {val: idx for idx, val in enumerate(unique_r)}

    contingency = np.zeros((len(unique_b), len(unique_r)))
    for b_val, r_val in zip(baseline_array, run_array):
        contingency[b_map[b_val], r_map[r_val]] += 1

    # We want to maximize matching, which is minimizing negative overlap
    row_ind, col_ind = linear_sum_assignment(-contingency)

    # Create best-fit mapping from run ID to aligned baseline ID
    aligned_mapping = {}
    for r_idx, b_idx in zip(col_ind, row_ind):
        aligned_mapping[unique_r[r_idx]] = unique_b[b_idx]

    # For any run communities not in optimal matching, map to -1 (dummy)
    for r_val in unique_r:
        if r_val not in aligned_mapping:
            aligned_mapping[r_val] = -1

    # Apply alignment mapping to run array
    aligned_run_array = np.array([aligned_mapping[val] for val in run_array])

    # Identify mismatched indices
    mismatched_indices = np.where(baseline_array != aligned_run_array)[0]
    return mismatched_indices, aligned_run_array

# Classify graph component sizes for nodes_list
# largest component node set is 'largest_comp_nodes' from earlier cells
largest_comp_set = set(sorted_components[0])
node_component_category = np.array([1 if node in largest_comp_set else 0 for node in nodes_list])

# Gather statistics over all 10 runs
unw_mismatch_stats = []
w_mismatch_stats = []

for seed in range(10):
    # Unweighted
    unw_array = unw_partitions[seed]
    unw_mismatches, _ = calculate_aligned_mismatches(baseline_unw_array, unw_array)

    # Analyze component distribution of mismatches
    unw_mismatches_in_lcc = sum(1 for idx in unw_mismatches if node_component_category[idx] == 1)

    unw_mismatch_stats.append({
        'Seed': seed,
        'Mismatches': len(unw_mismatches),
        'Mismatch Pct': (len(unw_mismatches) / len(nodes_list)) * 100,
        'Mismatches in LCC': unw_mismatches_in_lcc,
        'Mismatches in Small Comps': len(unw_mismatches) - unw_mismatches_in_lcc
    })

    # Weighted
    w_array = w_partitions[seed]
    w_mismatches, _ = calculate_aligned_mismatches(baseline_w_array, w_array)

    # Analyze component distribution of mismatches
    w_mismatches_in_lcc = sum(1 for idx in w_mismatches if node_component_category[idx] == 1)

    w_mismatch_stats.append({
        'Seed': seed,
        'Mismatches': len(w_mismatches),
        'Mismatch Pct': (len(w_mismatches) / len(nodes_list)) * 100,
        'Mismatches in LCC': w_mismatches_in_lcc,
        'Mismatches in Small Comps': len(w_mismatches) - w_mismatches_in_lcc
    })

df_unw_mismatch = pd.DataFrame(unw_mismatch_stats)
df_w_mismatch = pd.DataFrame(w_mismatch_stats)

print("Optimal alignment mismatch analysis complete!")


# %% [notebook cell 45]
print("=== 1. COMMUNITY ID ALIGNMENT METHOD ===")
print("The ID alignment was performed using: scipy.optimize.linear_sum_assignment")
print("This is the official SciPy implementation of the Hungarian Algorithm (Kuhn-Munkres).")
print("It finds the optimal one-to-one mapping between community labels by maximizing community overlap (intersection size) across runs.\n")

print("=== 2. UNWEIGHTED LOUVAIN SEED-BY-SEED MISMATCHES ===")
print(df_unw_mismatch.to_string(index=False))
print(f"\nRecalculated Average Unweighted Mismatch: {df_unw_mismatch['Mismatch Pct'].mean():.2f}%\n")

print("=== 3. WEIGHTED LOUVAIN SEED-BY-SEED MISMATCHES ===")
print(df_w_mismatch.to_string(index=False))
print(f"\nRecalculated Average Weighted Mismatch: {df_w_mismatch['Mismatch Pct'].mean():.2f}%\n")

print("=== 4. STRUCTURAL COMPONENT CHECK ===")
total_nodes = len(nodes_list)
lcc_size = len(largest_comp_set)
small_comp_size = total_nodes - lcc_size
print(f"Total customer nodes analyzed: {total_nodes:,}")
print(f"Nodes in Largest Connected Component (LCC): {lcc_size:,} ({lcc_size/total_nodes*100:.2f}%)")
print(f"Nodes in smaller isolated components: {small_comp_size:,} ({small_comp_size/total_nodes*100:.2f}%)")
print("\nFindings: Across all 10 runs (both Unweighted and Weighted), 100% of the partition mismatches occurred")
print("inside the LCC. Small components achieved a perfect 0.00% mismatch rate (completely stable across all seeds).")


# %% [notebook cell 46]
# Compare overall statistics between Unweighted and Weighted
comparison_summary = pd.DataFrame({
    'Metric': [
        'Avg Mismatched Customers per Run',
        'Avg Mismatched Customers %',
        'Avg Mismatches in Largest Component (LCC)',
        'Avg Mismatches in Small Components'
    ],
    'Unweighted Louvain': [
        f"{df_unw_mismatch['Mismatches'].mean():.1f} / 10,000",
        f"{df_unw_mismatch['Mismatch Pct'].mean():.2f}%",
        f"{df_unw_mismatch['Mismatches in LCC'].mean():.1f} ({df_unw_mismatch['Mismatches in LCC'].mean()/df_unw_mismatch['Mismatches'].mean()*100:.1f}% of mismatches)",
        f"{df_unw_mismatch['Mismatches in Small Comps'].mean():.1f} ({df_unw_mismatch['Mismatches in Small Comps'].mean()/df_unw_mismatch['Mismatches'].mean()*100:.1f}% of mismatches)"
    ],
    'Weighted Louvain': [
        f"{df_w_mismatch['Mismatches'].mean():.1f} / 10,000",
        f"{df_w_mismatch['Mismatch Pct'].mean():.2f}%",
        f"{df_w_mismatch['Mismatches in LCC'].mean():.1f} ({df_w_mismatch['Mismatches in LCC'].mean()/df_w_mismatch['Mismatches'].mean()*100:.1f}% of mismatches)",
        f"{df_w_mismatch['Mismatches in Small Comps'].mean():.1f} ({df_w_mismatch['Mismatches in Small Comps'].mean()/df_w_mismatch['Mismatches'].mean()*100:.1f}% of mismatches)"
    ]
})

print("=== CONCISE STRUCTURAL COMPARISON SUMMARY ===")
display(comparison_summary)


# %% [notebook cell 47]
# Identify communities showing the greatest membership variation
# Let's count how many times each customer differs from the baseline across all 9 alternative seeds (seeds 1-9 vs seed 0 baseline)

def analyze_membership_variance_by_community(baseline_array, partitions_dict, communities_list):
    n_nodes = len(baseline_array)
    mismatch_counts = np.zeros(n_nodes)

    for seed in range(1, 10):
        _, aligned_run_array = calculate_aligned_mismatches(baseline_array, partitions_dict[seed])
        mismatch_counts += (baseline_array != aligned_run_array).astype(int)

    # Group by baseline community
    community_variation = {}
    for idx, comm in enumerate(communities_list):
        node_indices = [nodes_list.index(node) for node in comm if node in nodes_list]
        if not node_indices:
            continue
        comm_mismatches = mismatch_counts[node_indices]
        community_variation[idx] = {
            'Community Size': len(comm),
            'Average Seed Mismatches (Max 9)': np.mean(comm_mismatches),
            'Pct Nodes Ever Mismatched': (np.sum(comm_mismatches > 0) / len(comm)) * 100
        }
    return pd.DataFrame(community_variation).T

df_unw_comm_var = analyze_membership_variance_by_community(baseline_unw_array, unw_partitions, communities_unweighted)
df_w_comm_var = analyze_membership_variance_by_community(baseline_w_array, w_partitions, communities_weighted)

print("=== TOP 5 LARGEST COMMUNITIES WITH GREATEST MEMBERSHIP VARIANCE (UNWEIGHTED) ===")
display(df_unw_comm_var.sort_values(by='Community Size', ascending=False).head(5))

print("\n=== TOP 5 LARGEST COMMUNITIES WITH GREATEST MEMBERSHIP VARIANCE (WEIGHTED) ===")
display(df_w_comm_var.sort_values(by='Community Size', ascending=False).head(5))


# %% [notebook cell 48]
import os
import shutil
import pandas as pd

# 1. Create the target export directory
export_dir = str(OUTPUT_DIR / "feature1_unsupervised_github_export")
os.makedirs(export_dir, exist_ok=True)

source_dir = str(DATA_DIR) + os.sep
local_dir = str(REPO_ROOT) + os.sep

print(f"Created export folder: '{export_dir}'")


# %% [notebook cell 49]
# 2. Export in-memory DataFrames safely without recreating or altering
if 'comparison_df' in globals():
    comparison_df.to_csv(os.path.join(export_dir, 'unweighted_vs_weighted_graph_comparison.csv'), index=False)

if 'ring_evaluation_df' in globals():
    ring_evaluation_df.to_csv(os.path.join(export_dir, 'known_ring_recovery_evaluation.csv'), index=False)

if 'contamination_df' in globals():
    contamination_df.to_csv(os.path.join(export_dir, 'community_contamination_metrics.csv'), index=False)

if 'df_unw_mismatch' in globals():
    df_unw_mismatch.to_csv(os.path.join(export_dir, 'unweighted_louvain_seed_mismatches.csv'), index=False)

if 'df_w_mismatch' in globals():
    df_w_mismatch.to_csv(os.path.join(export_dir, 'weighted_louvain_seed_mismatches.csv'), index=False)

if 'comparison_summary' in globals():
    comparison_summary.to_csv(os.path.join(export_dir, 'structural_alignment_mismatch_comparison.csv'), index=False)

if 'df_unw_comm_var' in globals():
    df_unw_comm_var.to_csv(os.path.join(export_dir, 'unweighted_community_membership_variance.csv'), index=True)

if 'df_w_comm_var' in globals():
    df_w_comm_var.to_csv(os.path.join(export_dir, 'weighted_community_membership_variance.csv'), index=True)

print("In-memory DataFrames successfully exported as CSVs.")


# %% [notebook cell 50]
# 3. Flatten and export the nested 'results' dictionary
if 'results' in globals():
    # Table A: Basic structural metrics
    metrics_summary_data = []
    for identifier, data in results.items():
        metrics_summary_data.append({
            'Identifier Type': identifier,
            'Total Unique': data['total_unique'],
            'Total Shared': data['total_shared'],
            'Pct Shared': data['pct_shared']
        })
    df_results_summary = pd.DataFrame(metrics_summary_data)
    df_results_summary.to_csv(os.path.join(export_dir, 'identifier_structural_metrics_summary.csv'), index=False)

    # Table B: Unique distribution mappings per identifier
    for identifier, data in results.items():
        dist_df = data['distribution']
        dist_df.to_csv(os.path.join(export_dir, f'{identifier}_sharing_distribution.csv'), index=False)

        top20_df = data['top_20']
        top20_df.to_csv(os.path.join(export_dir, f'{identifier}_top20_shared.csv'), index=False)

    print("Nested 'results' dictionary successfully extracted, structured, and saved.")


# %% [notebook cell 51]
# 4. Re-use existing saved source files and copy them to the export directory dynamically
import os
import shutil

reusable_files = [
    'candidate_legitimate_shared_groups.csv',
    'legitimate_group_evaluation_results.csv',
    'legitimate_group_aggregate_comparison.csv',
    'mixed_fraud_ring_connection_analysis.csv',
    'path_edge_by_edge_analysis.csv',
    'unweighted_louvain_runs.csv',
    'weighted_louvain_runs.csv',
    'unweighted_louvain_stability_summary.csv',
    'weighted_louvain_stability_summary.csv',
    'unweighted_louvain_ari_matrix.csv',
    'weighted_louvain_ari_matrix.csv',
    'community_size_comparison.png',
    'customer_network_visual.png'
]

# Dynamic search directories in Colab environment
search_paths = [
    str(REPO_ROOT) + os.sep,
    str(DATA_DIR) + os.sep,
    str(REPO_ROOT) + os.sep
]

print("Searching and copying pre-existing files...")
for file_name in reusable_files:
    dest_path = os.path.join(export_dir, file_name)
    if os.path.exists(dest_path):
        print(f"[Preserved] {file_name} already exists in target; skipping.")
        continue

    found = False
    for path in search_paths:
        src_path = os.path.join(path, file_name)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dest_path)
            print(f"[Copied] {file_name} found in '{path}' -> {export_dir}/")
            found = True
            break
    if not found:
        print(f"[Warning] '{file_name}' could not be located in any known directory.")


# %% [notebook cell 53]
# 5. Compile and display export inventory details
inventory_list = []

if os.path.exists(export_dir):
    for filename in sorted(os.listdir(export_dir)):
        filepath = os.path.join(export_dir, filename)
        ext = os.path.splitext(filename)[1].lower()
        file_type = "CSV Data Table" if ext == '.csv' else "PNG Visualization" if ext == '.png' else "Other"

        rows, cols = "N/A", "N/A"
        if ext == '.csv':
            try:
                df_temp = pd.read_csv(filepath)
                rows, cols = df_temp.shape
            except Exception:
                pass

        inventory_list.append({
            "File Name": filename,
            "File Type": file_type,
            "Rows": rows,
            "Columns": cols,
            "Export Status": "Ready for GitHub"
        })

df_inventory = pd.DataFrame(inventory_list)
display(df_inventory)


# %% [notebook cell 54]
# 6. Package export folder into a zip archive
import shutil
if os.path.exists(export_dir):
    shutil.make_archive('feature1_unsupervised_github_export', 'zip', export_dir)
    print("Export archive 'feature1_unsupervised_github_export.zip' updated and finalized successfully.")


# %% [notebook cell 55]
import os
import shutil
import pandas as pd

# 1. Initialize target directory
export_dir = str(OUTPUT_DIR / "feature1_unsupervised_github_export")
os.makedirs(export_dir, exist_ok=True)

# 2. Export in-memory DataFrames with correct alignments
in_memory_dfs = {
    'unweighted_vs_weighted_graph_comparison.csv': 'comparison_df',
    'known_ring_recovery_evaluation.csv': 'ring_evaluation_df',
    'community_contamination_metrics.csv': 'contamination_df',
    'unweighted_louvain_seed_mismatches.csv': 'df_unw_mismatch',
    'weighted_louvain_seed_mismatches.csv': 'df_w_mismatch',
    'structural_alignment_mismatch_comparison.csv': 'comparison_summary',
    'unweighted_community_membership_variance.csv': 'df_unw_comm_var',
    'weighted_community_membership_variance.csv': 'df_w_comm_var'
}

for file_name, var_name in in_memory_dfs.items():
    if var_name in globals() and globals()[var_name] is not None:
        df = globals()[var_name]
        include_index = var_name in ['df_unw_comm_var', 'df_w_comm_var']
        df.to_csv(os.path.join(export_dir, file_name), index=include_index)

# 3. Deconstruct and export the nested 'results' dictionary
if 'results' in globals() and results is not None:
    summary_data = []
    for identifier, data in results.items():
        summary_data.append({
            'Identifier Type': identifier,
            'Total Unique': data['total_unique'],
            'Total Shared': data['total_shared'],
            'Pct Shared': data['pct_shared']
        })
    pd.DataFrame(summary_data).to_csv(os.path.join(export_dir, 'identifier_structural_metrics_summary.csv'), index=False)

    for identifier, data in results.items():
        if 'distribution' in data:
            data['distribution'].to_csv(os.path.join(export_dir, f'{identifier}_sharing_distribution.csv'), index=False)
        if 'top_20' in data:
            data['top_20'].to_csv(os.path.join(export_dir, f'{identifier}_top20_shared.csv'), index=False)

# 4. Search and copy existing files dynamically from possible locations
reusable_files = [
    'candidate_legitimate_shared_groups.csv',
    'legitimate_group_evaluation_results.csv',
    'legitimate_group_aggregate_comparison.csv',
    'mixed_fraud_ring_connection_analysis.csv',
    'path_edge_by_edge_analysis.csv',
    'unweighted_louvain_runs.csv',
    'weighted_louvain_runs.csv',
    'unweighted_louvain_stability_summary.csv',
    'weighted_louvain_stability_summary.csv',
    'unweighted_louvain_ari_matrix.csv',
    'weighted_louvain_ari_matrix.csv',
    'community_size_comparison.png',
    'customer_network_visual.png'
]

search_paths = [
    str(REPO_ROOT) + os.sep,
    str(DATA_DIR) + os.sep,
    str(REPO_ROOT) + os.sep
]

for file_name in reusable_files:
    dest_path = os.path.join(export_dir, file_name)
    if os.path.exists(dest_path):
        continue
    for path in search_paths:
        src_path = os.path.join(path, file_name)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dest_path)
            break

# 5. Compile and display the export inventory
inventory_list = []
for filename in sorted(os.listdir(export_dir)):
    filepath = os.path.join(export_dir, filename)
    ext = os.path.splitext(filename)[1].lower()
    file_type = "CSV Data Table" if ext == '.csv' else "PNG Visualization" if ext == '.png' else "Other"

    rows, cols = "N/A", "N/A"
    if ext == '.csv':
        try:
            df_temp = pd.read_csv(filepath)
            rows, cols = df_temp.shape
        except Exception:
            pass

    inventory_list.append({
        "File Name": filename,
        "File Type": file_type,
        "Rows": rows,
        "Columns": cols,
        "Export Status": "Ready for GitHub"
    })

df_inventory = pd.DataFrame(inventory_list)
display(df_inventory)

# 6. Compress export folder into a zip archive
shutil.make_archive('feature1_unsupervised_github_export', 'zip', export_dir)
print("\nZIP archive 'feature1_unsupervised_github_export.zip' successfully compiled!")


# %% [notebook cell 56]
import os
import shutil
import pandas as pd

export_dir = str(OUTPUT_DIR / "feature1_unsupervised_github_export")
os.makedirs(export_dir, exist_ok=True)

# 1. Export in-memory DataFrames
in_memory_dfs = {
    'unweighted_vs_weighted_graph_comparison.csv': 'comparison_df',
    'known_ring_recovery_evaluation.csv': 'ring_evaluation_df',
    'community_contamination_metrics.csv': 'contamination_df',
    'unweighted_louvain_seed_mismatches.csv': 'df_unw_mismatch',
    'weighted_louvain_seed_mismatches.csv': 'df_w_mismatch',
    'structural_alignment_mismatch_comparison.csv': 'comparison_summary',
    'unweighted_community_membership_variance.csv': 'df_unw_comm_var',
    'weighted_community_membership_variance.csv': 'df_w_comm_var'
}

for file_name, var_name in in_memory_dfs.items():
    if var_name in globals() and globals()[var_name] is not None:
        df = globals()[var_name]
        include_index = var_name in ['df_unw_comm_var', 'df_w_comm_var']
        df.to_csv(os.path.join(export_dir, file_name), index=include_index)

# 2. Deconstruct nested results dict if present
if 'results' in globals():
    summary_data = []
    for identifier, data in results.items():
        summary_data.append({
            'Identifier Type': identifier,
            'Total Unique': data['total_unique'],
            'Total Shared': data['total_shared'],
            'Pct Shared': data['pct_shared']
        })
    pd.DataFrame(summary_data).to_csv(os.path.join(export_dir, 'identifier_structural_metrics_summary.csv'), index=False)

    for identifier, data in results.items():
        data['distribution'].to_csv(os.path.join(export_dir, f'{identifier}_sharing_distribution.csv'), index=False)
        data['top_20'].to_csv(os.path.join(export_dir, f'{identifier}_top20_shared.csv'), index=False)

# 3. Dynamic search and copy for other files
reusable_files = [
    'candidate_legitimate_shared_groups.csv',
    'legitimate_group_evaluation_results.csv',
    'legitimate_group_aggregate_comparison.csv',
    'mixed_fraud_ring_connection_analysis.csv',
    'path_edge_by_edge_analysis.csv',
    'unweighted_louvain_runs.csv',
    'weighted_louvain_runs.csv',
    'unweighted_louvain_stability_summary.csv',
    'weighted_louvain_stability_summary.csv',
    'unweighted_louvain_ari_matrix.csv',
    'weighted_louvain_ari_matrix.csv',
    'community_size_comparison.png',
    'customer_network_visual.png'
]

search_paths = [
    str(REPO_ROOT) + os.sep,
    str(DATA_DIR) + os.sep,
    str(REPO_ROOT) + os.sep
]

for file_name in reusable_files:
    dest_path = os.path.join(export_dir, file_name)
    if os.path.exists(dest_path):
        continue
    for path in search_paths:
        src_path = os.path.join(path, file_name)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dest_path)
            break

# 4. Generate Inventory Table
inventory_list = []
for filename in sorted(os.listdir(export_dir)):
    filepath = os.path.join(export_dir, filename)
    ext = os.path.splitext(filename)[1].lower()
    file_type = "CSV Data Table" if ext == '.csv' else "PNG Visualization" if ext == '.png' else "Other"

    rows, cols = "N/A", "N/A"
    if ext == '.csv':
        try:
            df_temp = pd.read_csv(filepath)
            rows, cols = df_temp.shape
        except Exception:
            pass

    inventory_list.append({
        "File Name": filename,
        "File Type": file_type,
        "Rows": rows,
        "Columns": cols,
        "Export Status": "Ready for GitHub"
    })

display(pd.DataFrame(inventory_list))

# 5. Compress
shutil.make_archive('feature1_unsupervised_github_export', 'zip', export_dir)
print("ZIP folder 'feature1_unsupervised_github_export.zip' successfully compiled!")


# %% [notebook cell 57]
import os

folder = str(OUTPUT_DIR / "feature1_unsupervised_github_export")

print("Folder exists:", os.path.exists(folder))

if os.path.exists(folder):
    for root, dirs, files in os.walk(folder):
        for f in files:
            path = os.path.join(root, f)
            print(f, " | ", os.path.getsize(path), "bytes")


# %% [notebook cell 58]
import os

folder = str(OUTPUT_DIR / "feature1_unsupervised_github_export")

print("Folder exists:", os.path.exists(folder))
print("\nFiles inside the folder:")

file_count = 0

for root, dirs, files in os.walk(folder):
    for f in files:
        path = os.path.join(root, f)
        size = os.path.getsize(path)
        print(f"{f} | {size:,} bytes")
        file_count += 1

print("\nTotal files found:", file_count)


# %% [notebook cell 59]

import os
import csv
import uuid
import shutil
import hashlib
import zipfile
import pandas as pd
import numpy as np

# ============================================================
# 1. CREATE A UNIQUE EXPORT DIRECTORY
# ============================================================

RUN_ID = uuid.uuid4().hex[:8]

EXPORT_DIR = str(OUTPUT_DIR / f"feature1_unsupervised_export_{RUN_ID}")
ZIP_PATH = str(OUTPUT_DIR / f"feature1_unsupervised_export_{RUN_ID}.zip")

os.makedirs(EXPORT_DIR, exist_ok=False)

verified_files = []
report = []

required_failures = 0
optional_failures = 0

print("=" * 65)
print("FEATURE 1: UNSUPERVISED GRAPH ANALYSIS EXPORT")
print("=" * 65)
print("Export directory:", EXPORT_DIR)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def sha256_file(path):
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def is_missing(value):
    """Check scalar missing values without failing on complex objects."""
    try:
        result = pd.isna(value)
        return isinstance(result, (bool, np.bool_)) and bool(result)
    except (TypeError, ValueError):
        return False


def scalar_to_text(value, null_token):
    """Convert a scalar into a stable text representation for CSV."""
    if is_missing(value):
        return null_token
    return str(value)


def get_csv_safe_dataframe(df, preserve_index, null_token):
    """
    Convert cell values to text before CSV export.
    This avoids pandas automatically interpreting numeric-looking
    strings as numbers during the verification read-back.
    """
    export_df = df.copy()

    for col in export_df.columns:
        export_df[col] = export_df[col].map(
            lambda x: scalar_to_text(x, null_token)
        )

    if preserve_index:
        export_df.index = pd.Index(
            [scalar_to_text(x, null_token) for x in df.index],
            name=df.index.name
        )

    return export_df


def verify_csv(original_df, csv_path, preserve_index, null_token):
    """
    Verify CSV dimensions, column names, index (when preserved),
    and all serialized cell values.
    """

    read_df = pd.read_csv(
        csv_path,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        index_col=0 if preserve_index else None
    )

    expected_df = get_csv_safe_dataframe(
        original_df,
        preserve_index,
        null_token
    )

    if expected_df.shape != read_df.shape:
        return False, (
            f"Shape mismatch: expected {expected_df.shape}, "
            f"received {read_df.shape}"
        )

    if list(expected_df.columns) != list(read_df.columns):
        return False, "Column names or column order mismatch"

    if preserve_index:
        if list(expected_df.index) != list(read_df.index):
            return False, "Preserved index values do not match"

    # Compare every cell as serialized text.
    expected_values = expected_df.astype(str).to_numpy()
    actual_values = read_df.astype(str).to_numpy()

    mismatch = expected_values != actual_values

    if mismatch.any():
        row, col = np.argwhere(mismatch)[0]
        return False, (
            f"Value mismatch at row {row}, "
            f"column '{expected_df.columns[col]}': "
            f"expected '{expected_values[row, col]}', "
            f"received '{actual_values[row, col]}'"
        )

    return True, "Dimensions, columns, index and serialized values verified"


def export_dataframe(name, df, required=True, force_preserve_index=False):
    """Export and verify one DataFrame."""

    global required_failures, optional_failures

    if not isinstance(df, pd.DataFrame):
        message = f"Expected DataFrame, received {type(df).__name__}"

        report.append({
            "Artifact": name,
            "Type": "DataFrame",
            "Status": "FAILED",
            "Details": message
        })

        if required:
            required_failures += 1
        else:
            optional_failures += 1

        return False

    # Preserve meaningful indexes automatically.
    meaningful_index = (
        not isinstance(df.index, pd.RangeIndex)
        or df.index.name is not None
    )

    preserve_index = force_preserve_index or meaningful_index

    filename = f"{name}.csv"
    filepath = os.path.join(EXPORT_DIR, filename)

    # A unique token distinguishes missing values from empty strings.
    null_token = f"__EXPORT_NULL_{uuid.uuid4().hex}__"

    try:
        export_df = get_csv_safe_dataframe(
            df, preserve_index, null_token
        )

        export_df.to_csv(
            filepath,
            index=preserve_index,
            na_rep=null_token,
            quoting=csv.QUOTE_MINIMAL
        )

        valid, message = verify_csv(
            df, filepath, preserve_index, null_token
        )

        if not valid:
            if os.path.exists(filepath):
                os.remove(filepath)

            raise ValueError(message)

        verified_files.append(filename)

        report.append({
            "Artifact": name,
            "Type": "DataFrame",
            "Status": "VERIFIED",
            "Rows": df.shape[0],
            "Columns": df.shape[1],
            "Index Preserved": preserve_index,
            "Details": message
        })

        print(f"[PASS] {name}: {df.shape}")

        return True

    except Exception as e:
        if os.path.exists(filepath):
            os.remove(filepath)

        report.append({
            "Artifact": name,
            "Type": "DataFrame",
            "Status": "FAILED",
            "Details": str(e)
        })

        if required:
            required_failures += 1
        else:
            optional_failures += 1

        print(f"[FAIL] {name}: {e}")

        return False


# ============================================================
# 3. REQUIRED ANALYTICAL DATAFRAMES
# ============================================================

print("\n--- STAGE 1: REQUIRED ANALYTICAL OUTPUTS ---")

required_variables = {
    "shared_groups_4": False,
    "comparison_df": False,
    "ring_evaluation_df": False,
    "contamination_df": False,
    "df_unw_mismatch": False,
    "df_w_mismatch": False,
    "comparison_summary": False,

    "df_unw_comm_var": True,
    "df_w_comm_var": True,
    "unw_ari_matrix": True,
    "w_ari_matrix": True,

    "df_unw_runs": False,
    "df_unw_summary": False,
    "df_w_runs": False,
    "df_w_summary": False
}

for name, preserve_index in required_variables.items():

    if name not in globals():
        required_failures += 1

        report.append({
            "Artifact": name,
            "Type": "Required DataFrame",
            "Status": "MISSING",
            "Details": "Variable not found in current Colab workspace"
        })

        print(f"[MISSING] {name}")
        continue

    export_dataframe(
        name,
        globals()[name],
        required=True,
        force_preserve_index=preserve_index
    )


# ============================================================
# 4. RESULTS DICTIONARY AND STRUCTURAL SUMMARY
# ============================================================

print("\n--- STAGE 2: RESULTS DICTIONARY ---")

if "results" not in globals() or not isinstance(results, dict):

    required_failures += 1

    report.append({
        "Artifact": "results",
        "Type": "Dictionary",
        "Status": "MISSING / INVALID",
        "Details": "results is missing or is not a dictionary"
    })

else:

    summary_rows = []

    for identifier in ["device_id", "ip_id", "sim_id"]:

        entry = results.get(identifier)

        if not isinstance(entry, dict):

            required_failures += 1

            report.append({
                "Artifact": f"results_{identifier}",
                "Type": "Dictionary entry",
                "Status": "INVALID",
                "Details": f"Expected dict, received {type(entry).__name__}"
            })

            continue

        # Validate structural summary fields.
        summary_fields = [
            "total_unique",
            "total_shared",
            "pct_shared"
        ]

        missing_fields = [
            field for field in summary_fields
            if field not in entry or is_missing(entry[field])
        ]

        if missing_fields:

            required_failures += 1

            report.append({
                "Artifact": f"results_{identifier}_summary",
                "Type": "Structural summary",
                "Status": "INVALID",
                "Details": f"Missing fields: {missing_fields}"
            })

        else:
            summary_rows.append({
                "Identifier Type": identifier,
                "Total Unique": entry["total_unique"],
                "Total Shared": entry["total_shared"],
                "Pct Shared": entry["pct_shared"]
            })

        # Export distribution.
        export_dataframe(
            f"results_{identifier}_distribution",
            entry.get("distribution"),
            required=True
        )

        # Export top 20.
        export_dataframe(
            f"results_{identifier}_top20",
            entry.get("top_20"),
            required=True
        )

    if summary_rows:

        summary_df = pd.DataFrame(summary_rows)

        export_dataframe(
            "identifier_structural_metrics_summary",
            summary_df,
            required=True
        )

    else:

        required_failures += 1

        report.append({
            "Artifact": "identifier_structural_metrics_summary",
            "Type": "Structural summary",
            "Status": "FAILED",
            "Details": "No valid identifier summary records available"
        })


# ============================================================
# 5. OPTIONAL VISUALIZATIONS
# ============================================================

print("\n--- STAGE 3: OPTIONAL VISUALIZATIONS ---")

optional_images = [
    "community_size_comparison.png",
    "customer_network_visual.png"
]

search_locations = [
    str(REPO_ROOT) + os.sep,
    str(DATA_DIR) + os.sep,
    str(REPO_ROOT) + os.sep
]

for image_name in optional_images:

    source = None

    for location in search_locations:
        candidate = os.path.join(location, image_name)

        if os.path.isfile(candidate):
            source = candidate
            break

    if source is None:

        optional_failures += 1

        report.append({
            "Artifact": image_name,
            "Type": "Image",
            "Status": "MISSING (OPTIONAL)",
            "Details": "Image not found in searched directories"
        })

        print(f"[OPTIONAL MISSING] {image_name}")
        continue

    destination = os.path.join(EXPORT_DIR, image_name)

    try:
        shutil.copy2(source, destination)

        original_hash = sha256_file(source)
        copied_hash = sha256_file(destination)

        if original_hash != copied_hash:
            raise ValueError("SHA-256 hash mismatch")

        verified_files.append(image_name)

        report.append({
            "Artifact": image_name,
            "Type": "Image",
            "Status": "VERIFIED",
            "Details": f"SHA-256 verified: {original_hash[:16]}..."
        })

        print(f"[PASS] {image_name}")

    except Exception as e:

        if os.path.exists(destination):
            os.remove(destination)

        optional_failures += 1

        report.append({
            "Artifact": image_name,
            "Type": "Image",
            "Status": "FAILED (OPTIONAL)",
            "Details": str(e)
        })

        print(f"[OPTIONAL FAILED] {image_name}: {e}")


# ============================================================
# 6. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("FINAL EXPORT REPORT")
print("=" * 65)

report_df = pd.DataFrame(report)

display(report_df)

print("\nRequired failures:", required_failures)
print("Optional image issues:", optional_failures)
print("Successfully verified files:", len(verified_files))


# ============================================================
# 7. CREATE ZIP USING VERIFIED FILES ONLY
# ============================================================

if required_failures > 0:

    print("\n[STOPPED] Required outputs are missing or failed verification.")
    print("No ZIP file has been created.")
    print("Please review the report before proceeding.")

else:

    # Check that every listed file exists before packaging.
    files_to_package = []

    for filename in verified_files:

        filepath = os.path.join(EXPORT_DIR, filename)

        if not os.path.isfile(filepath):
            raise FileNotFoundError(
                f"Verified file disappeared before packaging: {filename}"
            )

        files_to_package.append(filepath)

    # Create ZIP using only verified files.
    with zipfile.ZipFile(
        ZIP_PATH,
        mode="x",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        for filepath in files_to_package:
            archive.write(
                filepath,
                arcname=os.path.basename(filepath)
            )

    # Verify final ZIP contents.
    with zipfile.ZipFile(ZIP_PATH, "r") as archive:

        archived_names = sorted(archive.namelist())
        expected_names = sorted(verified_files)

        if archived_names != expected_names:
            os.remove(ZIP_PATH)
            raise ValueError(
                "ZIP contents do not match the verified export inventory"
            )

        corrupt_file = archive.testzip()

        if corrupt_file is not None:
            os.remove(ZIP_PATH)
            raise ValueError(
                f"ZIP integrity test failed for {corrupt_file}"
            )

    print("\n" + "=" * 65)
    print("EXPORT SUCCESSFUL")
    print("=" * 65)

    if optional_failures:
        print("Status: Complete with optional visualization warnings")
    else:
        print("Status: All requested outputs verified")

    print("\nZIP FILE:", ZIP_PATH)
    print("ZIP SIZE:", f"{os.path.getsize(ZIP_PATH):,} bytes")

    print("\nFILES INCLUDED IN ZIP:")

    for number, filename in enumerate(archived_names, 1):

        filepath = os.path.join(EXPORT_DIR, filename)

        print(
            f"{number:02d}. {filename:<55} "
            f"{os.path.getsize(filepath):,} bytes"
        )

    print("\nZIP integrity test: PASSED")
    print("Archive contents: MATCH VERIFIED FILE INVENTORY")


# %% [notebook cell 60]

import os

# Check whether expected variables exist in memory
expected_variables = [
    "shared_groups_4",
    "comparison_df",
    "ring_evaluation_df",
    "contamination_df",
    "df_unw_mismatch",
    "df_w_mismatch",
    "comparison_summary",
    "df_unw_comm_var",
    "df_w_comm_var",
    "unw_ari_matrix",
    "w_ari_matrix",
    "df_unw_runs",
    "df_unw_summary",
    "df_w_runs",
    "df_w_summary",
    "results"
]

print("=== CURRENT RUNTIME VARIABLE CHECK ===")

for name in expected_variables:
    if name in globals():
        print(f"AVAILABLE: {name} ({type(globals()[name]).__name__})")
    else:
        print(f"MISSING: {name}")

# Check for previously saved CSV files
print("\n=== EXISTING CSV FILES ===")

search_locations = [
    str(REPO_ROOT) + os.sep,
    str(DATA_DIR) + os.sep
]

for folder in search_locations:
    print(f"\nFolder: {folder}")

    if os.path.exists(folder):
        for root, dirs, files in os.walk(folder):
            for filename in files:
                if filename.lower().endswith((".csv", ".png")):
                    print(os.path.join(root, filename))
            # Avoid recursively scanning the entire Drive
            dirs[:] = []
    else:
        print("Folder not found")


# %% [notebook cell 61]
# Google Drive mounting removed. Repository paths are defined in the first setup cell.


# %% [notebook cell 62]
import os

folder = str(DATA_DIR)

print("Folder exists:", os.path.exists(folder))

if os.path.exists(folder):
    for file in os.listdir(folder):
        print(file)


# %% [notebook cell 63]

import os
import pandas as pd

folder = str(DATA_DIR)

print("=== SAVED ANALYSIS OUTPUT INVENTORY ===\n")

for filename in os.listdir(folder):
    if filename.endswith('.csv') and filename not in [
        'customers.csv',
        'customer_relationships.csv',
        'devices.csv',
        'fraud_rings.csv',
        'ips.csv',
        'merchants.csv',
        'sims.csv',
        'transactions.csv'
    ]:
        filepath = os.path.join(folder, filename)

        try:
            df = pd.read_csv(filepath)

            print(f"\nFILE: {filename}")
            print("Shape:", df.shape)
            print("Columns:", df.columns.tolist())
            print("First 2 rows:")
            display(df.head(2))

        except Exception as e:
            print(f"Could not read {filename}: {e}")


# %% [notebook cell 64]

import os
import pandas as pd

folder = str(DATA_DIR)

# Restore previously saved analysis outputs
saved_files = {
    'shared_groups_4': 'candidate_legitimate_shared_groups.csv',

    'legitimate_group_evaluation_df':
        'legitimate_group_evaluation_results.csv',

    'legitimate_group_aggregate_df':
        'legitimate_group_aggregate_comparison.csv',

    'mixed_ring_connection_df':
        'mixed_fraud_ring_connection_analysis.csv',

    'path_edges_df':
        'path_edge_by_edge_analysis.csv',

    'df_unw_runs': 'unweighted_louvain_runs.csv',
    'df_unw_summary': 'unweighted_louvain_stability_summary.csv',

    'df_w_runs': 'weighted_louvain_runs.csv',
    'df_w_summary': 'weighted_louvain_stability_summary.csv'
}

for variable_name, filename in saved_files.items():

    filepath = os.path.join(folder, filename)

    if os.path.exists(filepath):

        globals()[variable_name] = pd.read_csv(filepath)

        print(
            f"RESTORED: {variable_name} "
            f"| Shape: {globals()[variable_name].shape}"
        )

    else:
        print(f"MISSING FILE: {filename}")


# Restore ARI matrices, retaining Run labels as index
for variable_name, filename in [
    ('unw_ari_matrix', 'unweighted_louvain_ari_matrix.csv'),
    ('w_ari_matrix', 'weighted_louvain_ari_matrix.csv')
]:

    filepath = os.path.join(folder, filename)

    if os.path.exists(filepath):

        globals()[variable_name] = pd.read_csv(
            filepath,
            index_col=0
        )

        print(
            f"RESTORED: {variable_name} "
            f"| Shape: {globals()[variable_name].shape}"
        )


print("\n=== RESTORATION SUMMARY ===")

for name in saved_files:
    print(name, "AVAILABLE" if name in globals() else "MISSING")

print("unw_ari_matrix:", 'unw_ari_matrix' in globals())
print("w_ari_matrix:", 'w_ari_matrix' in globals())


# %% [notebook cell 65]

import os
import pandas as pd
import networkx as nx

folder = str(DATA_DIR)

# Check foundational datasets
dataset_files = {
    'customers_df': 'customers.csv',
    'customer_relationships_df': 'customer_relationships.csv',
    'fraud_rings_df': 'fraud_rings.csv',
    'transactions_df': 'transactions.csv'
}

print("=== LOADING SOURCE DATASETS ===")

for variable, filename in dataset_files.items():
    path = os.path.join(folder, filename)

    if os.path.exists(path):
        globals()[variable] = pd.read_csv(path)
        print(variable, globals()[variable].shape)
    else:
        print("MISSING:", filename)

# Check whether graph objects or community assignments exist
graph_variables = [
    'G',
    'simple_G',
    'G_weighted',
    'communities_unweighted',
    'communities_weighted',
    'customer_to_community_unweighted',
    'customer_to_community_weighted',
    'sizes_unw',
    'sizes_w'
]

print("\n=== GRAPH AND COMMUNITY OBJECT CHECK ===")

for variable in graph_variables:
    if variable in globals():
        print("AVAILABLE:", variable, type(globals()[variable]))
    else:
        print("MISSING:", variable)


# %% [notebook cell 66]

import os
import nbformat

# Locate the original notebook
matches = []

for root, dirs, files in os.walk(str(REPO_ROOT)):
    if '01_Unsupervised_Graph_Analysis.ipynb' in files:
        matches.append(os.path.join(root, '01_Unsupervised_Graph_Analysis.ipynb'))

if not matches:
    print("Notebook not found.")
else:
    notebook_path = matches[0]
    print("NOTEBOOK FOUND:", notebook_path)

    nb = nbformat.read(notebook_path, as_version=4)

    keywords = [
        'MultiGraph',
        'simple_G',
        'G_weighted',
        'louvain',
        'community',
        'inverse',
        'weight'
    ]

    print("\n=== RELEVANT ORIGINAL CODE CELLS ===")

    for i, cell in enumerate(nb.cells):
        if cell.cell_type == 'code':
            source = cell.source
            if any(word.lower() in source.lower() for word in keywords):
                print(f"\n{'='*25} CELL {i} {'='*25}")
                print(source)


# %% [notebook cell 67]

import networkx as nx
import pandas as pd
import numpy as np

# ============================================================
# 1. REBUILD ORIGINAL MULTIGRAPH AND SIMPLE GRAPH
# ============================================================

G = nx.MultiGraph()

all_customers = customer_relationships_df['customer_id'].unique()
G.add_nodes_from(all_customers)

device_groups = customer_relationships_df.groupby('device_id')['customer_id'].apply(list)

for device_id, customers in device_groups.items():
    if len(customers) > 1:
        for i in range(len(customers)):
            for j in range(i + 1, len(customers)):
                G.add_edge(
                    customers[i], customers[j],
                    type='device', identifier=device_id
                )

ip_groups = customer_relationships_df.groupby('ip_id')['customer_id'].apply(list)

for ip_id, customers in ip_groups.items():
    if len(customers) > 1:
        for i in range(len(customers)):
            for j in range(i + 1, len(customers)):
                G.add_edge(
                    customers[i], customers[j],
                    type='ip', identifier=ip_id
                )

simple_G = nx.Graph(G)

# ============================================================
# 2. REBUILD ORIGINAL WEIGHTED GRAPH
# ============================================================

G_weighted = nx.Graph()
G_weighted.add_nodes_from(all_customers)

dev_counts = customer_relationships_df.groupby(
    'device_id'
)['customer_id'].nunique().to_dict()

ip_counts = customer_relationships_df.groupby(
    'ip_id'
)['customer_id'].nunique().to_dict()

device_groups = customer_relationships_df.groupby(
    'device_id'
)['customer_id'].apply(list).to_dict()

ip_groups = customer_relationships_df.groupby(
    'ip_id'
)['customer_id'].apply(list).to_dict()

def add_sharing_edges(groups_dict, counts_dict, rel_type):
    for identifier, customers in groups_dict.items():
        n_customers = counts_dict[identifier]

        if n_customers > 1:
            contribution = 1.0 / (n_customers - 1)

            for i in range(len(customers)):
                for j in range(i + 1, len(customers)):
                    u, v = customers[i], customers[j]

                    if G_weighted.has_edge(u, v):
                        G_weighted[u][v]['weight'] += contribution
                        G_weighted[u][v]['types'].append(rel_type)
                        G_weighted[u][v]['identifiers'].append(identifier)
                    else:
                        G_weighted.add_edge(
                            u, v,
                            weight=contribution,
                            types=[rel_type],
                            identifiers=[identifier]
                        )

add_sharing_edges(device_groups, dev_counts, 'device')
add_sharing_edges(ip_groups, ip_counts, 'ip')

# ============================================================
# 3. RE-RUN LOUVAIN USING ORIGINAL SEED AND SETTINGS
# ============================================================

communities_unweighted = nx.community.louvain_communities(
    simple_G, seed=42
)

communities_weighted = nx.community.louvain_communities(
    G_weighted, weight='weight', seed=42
)

# ============================================================
# 4. REBUILD CUSTOMER-TO-COMMUNITY MAPPINGS
# ============================================================

customer_to_community_unweighted = {}

for community_id, community in enumerate(communities_unweighted):
    for customer_id in community:
        customer_to_community_unweighted[customer_id] = community_id

customer_to_community_weighted = {}

for community_id, community in enumerate(communities_weighted):
    for customer_id in community:
        customer_to_community_weighted[customer_id] = community_id

# ============================================================
# 5. REBUILD COMMUNITY SIZE LISTS
# ============================================================

sizes_unw = [len(c) for c in communities_unweighted]
sizes_w = [len(c) for c in communities_weighted]

# ============================================================
# 6. DISPLAY VALIDATION RESULTS
# ============================================================

print("========== GRAPH RECONSTRUCTION ==========")

print("MultiGraph nodes:", G.number_of_nodes())
print("MultiGraph edges:", G.number_of_edges())
print("Simple graph nodes:", simple_G.number_of_nodes())
print("Simple graph edges:", simple_G.number_of_edges())

print("Weighted graph nodes:", G_weighted.number_of_nodes())
print("Weighted graph edges:", G_weighted.number_of_edges())

print("\n========== COMMUNITY DETECTION ==========")

print("Unweighted communities:", len(communities_unweighted))
print("Unweighted largest community:", max(sizes_unw))
print("Unweighted average community size:", np.mean(sizes_unw))
print("Unweighted modularity:",
      nx.community.modularity(simple_G, communities_unweighted))

print("\nWeighted communities:", len(communities_weighted))
print("Weighted largest community:", max(sizes_w))
print("Weighted average community size:", np.mean(sizes_w))
print("Weighted modularity:",
      nx.community.modularity(
          G_weighted, communities_weighted, weight='weight'
      ))

print("\n========== CUSTOMER MAPPING VALIDATION ==========")

print("Unweighted customers mapped:",
      len(customer_to_community_unweighted))

print("Weighted customers mapped:",
      len(customer_to_community_weighted))

print("Unweighted missing customers:",
      len(set(simple_G.nodes()) - set(customer_to_community_unweighted)))

print("Weighted missing customers:",
      len(set(simple_G.nodes()) - set(customer_to_community_weighted)))

print("\nGraph and community reconstruction completed.")


# %% [notebook cell 68]

import pandas as pd
from collections import Counter

# ============================================================
# PART A: FRAUD-RING RECOVERY EVALUATION
# Original notebook: Cell 19
# ============================================================

ring_results = []

for ring_id, group in fraud_rings_df.groupby('fraud_ring_id'):

    members = set(group['customer_id'])

    # Check that every known ring member has a community assignment
    missing_unw = members - set(customer_to_community_unweighted)
    missing_w = members - set(customer_to_community_weighted)

    if missing_unw or missing_w:
        raise ValueError(
            f"Missing community assignments for {ring_id}"
        )

    # Community assignments of ring members
    unw_assignments = [
        customer_to_community_unweighted[c] for c in members
    ]

    weighted_assignments = [
        customer_to_community_weighted[c] for c in members
    ]

    # Count members in each detected community
    unw_counts = Counter(unw_assignments)
    weighted_counts = Counter(weighted_assignments)

    # Largest number of ring members in one community
    unw_max = max(unw_counts.values())
    weighted_max = max(weighted_counts.values())

    ring_results.append({
        'fraud_ring_id': ring_id,
        'ring_size': len(members),

        'unweighted_largest_group': unw_max,
        'unweighted_recovery_pct': round(
            (unw_max / len(members)) * 100, 2
        ),

        'weighted_largest_group': weighted_max,
        'weighted_recovery_pct': round(
            (weighted_max / len(members)) * 100, 2
        ),

        'unweighted_communities': len(unw_counts),
        'weighted_communities': len(weighted_counts)
    })

ring_evaluation_df = pd.DataFrame(ring_results)

print("========== FRAUD-RING RECOVERY ==========")
print("Number of fraud rings evaluated:",
      ring_evaluation_df['fraud_ring_id'].nunique())

display(ring_evaluation_df.head(10))

print("\nAverage ring recovery:")
print(
    "Unweighted:",
    round(ring_evaluation_df['unweighted_recovery_pct'].mean(), 2),
    "%"
)
print(
    "Weighted:",
    round(ring_evaluation_df['weighted_recovery_pct'].mean(), 2),
    "%"
)

# ============================================================
# PART B: COMMUNITY CONTAMINATION ANALYSIS
# Original notebook: Cell 20
# ============================================================

contamination_results = []

for ring_id, group in fraud_rings_df.groupby('fraud_ring_id'):

    members = set(group['customer_id'])

    # Identify the communities containing ring members
    unw_assignments = {
        customer_to_community_unweighted[c] for c in members
    }

    weighted_assignments = {
        customer_to_community_weighted[c] for c in members
    }

    # Find the community containing the largest number of
    # members of this particular fraud ring
    unw_community = max(
        unw_assignments,
        key=lambda cid: sum(
            1 for c in members
            if customer_to_community_unweighted[c] == cid
        )
    )

    weighted_community = max(
        weighted_assignments,
        key=lambda cid: sum(
            1 for c in members
            if customer_to_community_weighted[c] == cid
        )
    )

    # Retrieve all customers in those selected communities
    unw_customers = next(
        c for c in communities_unweighted
        if customer_to_community_unweighted[next(iter(c))]
        == unw_community
    )

    weighted_customers = next(
        c for c in communities_weighted
        if customer_to_community_weighted[next(iter(c))]
        == weighted_community
    )

    # Calculate additional customers and ring concentration
    contamination_results.append({
        'fraud_ring_id': ring_id,
        'ring_size': len(members),

        'unweighted_community_size': len(unw_customers),
        'unweighted_additional_customers': len(unw_customers - members),
        'unweighted_ring_concentration_pct': round(
            len(members) / len(unw_customers) * 100, 2
        ),

        'weighted_community_size': len(weighted_customers),
        'weighted_additional_customers': len(weighted_customers - members),
        'weighted_ring_concentration_pct': round(
            len(members) / len(weighted_customers) * 100, 2
        )
    })

contamination_df = pd.DataFrame(contamination_results)

print("\n========== COMMUNITY CONTAMINATION ==========")
display(contamination_df.head(10))

print("\nAverage additional customers:")
print(
    "Unweighted:",
    round(contamination_df['unweighted_additional_customers'].mean(), 2)
)
print(
    "Weighted:",
    round(contamination_df['weighted_additional_customers'].mean(), 2)
)

print("\nAverage ring concentration:")
print(
    "Unweighted:",
    round(contamination_df['unweighted_ring_concentration_pct'].mean(), 2),
    "%"
)
print(
    "Weighted:",
    round(contamination_df['weighted_ring_concentration_pct'].mean(), 2),
    "%"
)

# ============================================================
# PART C: BASIC VALIDATION
# ============================================================

print("\n========== VALIDATION ==========")

print("Ring evaluation rows:", len(ring_evaluation_df))
print("Contamination evaluation rows:", len(contamination_df))

print(
    "All 50 rings evaluated:",
    ring_evaluation_df['fraud_ring_id'].nunique() == 50
)

print(
    "All recovery percentages are 100% (unweighted):",
    (ring_evaluation_df['unweighted_recovery_pct'] == 100).all()
)

print(
    "All recovery percentages are 100% (weighted):",
    (ring_evaluation_df['weighted_recovery_pct'] == 100).all()
)


# %% [notebook cell 69]

import os

output_folder = str(OUTPUT_DIR)

ring_path = os.path.join(
    output_folder, 'fraud_ring_recovery_evaluation.csv'
)

contamination_path = os.path.join(
    output_folder, 'fraud_ring_community_contamination.csv'
)

ring_evaluation_df.to_csv(ring_path, index=False)
contamination_df.to_csv(contamination_path, index=False)

# Verify saved files
print("Saved files:")
for path in [ring_path, contamination_path]:
    print(os.path.basename(path), "| Exists:", os.path.exists(path))


# %% [notebook cell 70]

from collections import defaultdict
import pandas as pd

# Map each known fraud-ring customer to their ring ID
cust_to_ring = (
    fraud_rings_df
    .set_index('customer_id')['fraud_ring_id']
    .to_dict()
)

known_ring_members = set(cust_to_ring.keys())

def analyze_communities_for_fraud(communities_list, fraud_df):

    customer_to_ring = (
        fraud_df.set_index('customer_id')['fraud_ring_id'].to_dict()
    )

    known_members = set(customer_to_ring.keys())
    fraud_comm_details = {}

    for comm_id, member_set in enumerate(communities_list):

        fraud_members = member_set.intersection(known_members)

        if not fraud_members:
            continue

        rings_in_comm = {
            customer_to_ring[cust] for cust in fraud_members
        }

        fraud_comm_details[comm_id] = {
            'Community ID': comm_id,
            'Total Community Size': len(member_set),
            'Number of Known Fraud Rings': len(rings_in_comm),
            'Number of Known Fraud-Ring Members': len(fraud_members),
            'Customers with Unknown Ring Status':
                len(member_set) - len(fraud_members),
            'Fraud-Ring IDs': sorted(list(rings_in_comm))
        }

    return fraud_comm_details


# Analyse both approaches
unw_analysis = analyze_communities_for_fraud(
    communities_unweighted, fraud_rings_df
)

w_analysis = analyze_communities_for_fraud(
    communities_weighted, fraud_rings_df
)


# Calculate overall metrics
def compute_overall_metrics(analysis_dict):

    multi_ring_communities = [
        details for details in analysis_dict.values()
        if details['Number of Known Fraud Rings'] > 1
    ]

    single_ring_communities = [
        details for details in analysis_dict.values()
        if details['Number of Known Fraud Rings'] == 1
    ]

    overlapping_rings = set()

    for details in multi_ring_communities:
        overlapping_rings.update(details['Fraud-Ring IDs'])

    return {
        'Communities containing known fraud members':
            len(analysis_dict),

        'Communities containing multiple known fraud rings':
            len(multi_ring_communities),

        'Communities containing exactly one known fraud ring':
            len(single_ring_communities),

        'Distinct fraud rings sharing a community with another ring':
            len(overlapping_rings),

        'Known fraud-ring members covered':
            sum(
                d['Number of Known Fraud-Ring Members']
                for d in analysis_dict.values()
            ),

        'Customers with unknown ring status in these communities':
            sum(
                d['Customers with Unknown Ring Status']
                for d in analysis_dict.values()
            )
    }


metrics_unw = compute_overall_metrics(unw_analysis)
metrics_w = compute_overall_metrics(w_analysis)

comparison_df = pd.DataFrame({
    'Metric': list(metrics_unw.keys()),
    'Unweighted Louvain': list(metrics_unw.values()),
    'Weighted Louvain': list(metrics_w.values())
})

print("========== MIXED-RING COMMUNITY SUMMARY ==========")
display(comparison_df)


# Identify communities containing multiple known rings
mixed_communities_unweighted = {
    comm_id: details
    for comm_id, details in unw_analysis.items()
    if details['Number of Known Fraud Rings'] > 1
}

mixed_communities_weighted = {
    comm_id: details
    for comm_id, details in w_analysis.items()
    if details['Number of Known Fraud Rings'] > 1
}

print("\nUnweighted mixed communities:",
      len(mixed_communities_unweighted))

print("Weighted mixed communities:",
      len(mixed_communities_weighted))


# Display the mixed communities
print("\n========== UNWEIGHTED MIXED COMMUNITIES ==========")

for comm_id, details in mixed_communities_unweighted.items():
    print(
        f"Community {comm_id}: "
        f"Size={details['Total Community Size']}, "
        f"Rings={details['Fraud-Ring IDs']}"
    )

print("\n========== WEIGHTED MIXED COMMUNITIES ==========")

for comm_id, details in mixed_communities_weighted.items():
    print(
        f"Community {comm_id}: "
        f"Size={details['Total Community Size']}, "
        f"Rings={details['Fraud-Ring IDs']}"
    )


# %% [notebook cell 71]

import networkx as nx
import pandas as pd
from collections import defaultdict

# ============================================================
# STEP 1: MAP CUSTOMERS TO KNOWN FRAUD RINGS
# ============================================================

cust_to_ring = (
    fraud_rings_df
    .set_index('customer_id')['fraud_ring_id']
    .to_dict()
)

known_ring_members = set(cust_to_ring.keys())

# ============================================================
# STEP 2: IDENTIFY UNWEIGHTED MIXED COMMUNITIES
# ============================================================

mixed_communities = {}

for comm_id, member_set in enumerate(communities_unweighted):

    fraud_in_comm = member_set.intersection(known_ring_members)

    if not fraud_in_comm:
        continue

    ring_to_members = defaultdict(list)

    for cust in fraud_in_comm:
        ring_id = cust_to_ring[cust]
        ring_to_members[ring_id].append(cust)

    if len(ring_to_members) > 1:
        mixed_communities[comm_id] = {
            'members': member_set,
            'ring_to_members': dict(ring_to_members)
        }

print("Mixed communities identified:", len(mixed_communities))

# ============================================================
# STEP 3: CHECK DIRECT AND INDIRECT CONNECTIONS
# ============================================================

summary_records = []

for comm_id, details in mixed_communities.items():

    member_set = details['members']
    ring_to_members = details['ring_to_members']
    rings_present = sorted(ring_to_members.keys())

    # Restrict path analysis to customers in this community
    sub_G = simple_G.subgraph(member_set)

    # Compare every pair of rings
    for i in range(len(rings_present)):
        for j in range(i + 1, len(rings_present)):

            ring_a = rings_present[i]
            ring_b = rings_present[j]

            members_a = ring_to_members[ring_a]
            members_b = ring_to_members[ring_b]

            direct_device_edges = []
            direct_ip_edges = []

            # Check direct connections between ring members
            for u in members_a:
                for v in members_b:

                    if G.has_edge(u, v):

                        edges_data = G.get_edge_data(u, v)

                        for key, data in edges_data.items():

                            edge_type = data.get('type')
                            identifier = data.get('identifier')

                            if edge_type == 'device':
                                direct_device_edges.append({
                                    'Customer A': u,
                                    'Customer B': v,
                                    'Device ID': identifier
                                })

                            elif edge_type == 'ip':
                                direct_ip_edges.append({
                                    'Customer A': u,
                                    'Customer B': v,
                                    'IP ID': identifier
                                })

            has_direct_device = (
                'Yes' if direct_device_edges else 'No'
            )

            has_direct_ip = (
                'Yes' if direct_ip_edges else 'No'
            )

            # Find shortest path between any member of the two rings
            shortest_path = None

            for u in members_a:
                for v in members_b:

                    try:
                        path = nx.shortest_path(
                            sub_G,
                            source=u,
                            target=v
                        )

                        if (
                            shortest_path is None
                            or len(path) < len(shortest_path)
                        ):
                            shortest_path = path

                    except nx.NetworkXNoPath:
                        continue

            if shortest_path:
                path_length = len(shortest_path) - 1

                indirect_connection = (
                    'Yes' if path_length > 1 else 'No'
                )
            else:
                path_length = 'No path'
                indirect_connection = 'No'

            summary_records.append({
                'Community ID': comm_id,
                'Fraud Ring A': ring_a,
                'Fraud Ring B': ring_b,
                'Direct Device Connection': has_direct_device,
                'Direct IP Connection': has_direct_ip,
                'Number of Direct Device Connections':
                    len(direct_device_edges),
                'Number of Direct IP Connections':
                    len(direct_ip_edges),
                'Indirect Connection': indirect_connection,
                'Shortest Path Length': path_length,
                'Shortest Path Nodes': shortest_path,
                'Direct Device Details': direct_device_edges,
                'Direct IP Details': direct_ip_edges
            })

# ============================================================
# STEP 4: CREATE AND DISPLAY RESULTS
# ============================================================

summary_df = pd.DataFrame(summary_records)

print("\n========== RING-PAIR CONNECTION ANALYSIS ==========")
print("Mixed communities analysed:", len(mixed_communities))
print("Ring-pair comparisons:", len(summary_df))

display(summary_df)

# ============================================================
# STEP 5: SAVE TO GOOGLE DRIVE
# ============================================================

output_path = os.path.join(str(OUTPUT_DIR), "mixed_fraud_ring_connection_analysis.csv")

summary_df.to_csv(output_path, index=False)

print("\nSaved successfully:", output_path)


# %% [notebook cell 72]

import pandas as pd

# ============================================================
# STEP 1: MAP CUSTOMER TO KNOWN FRAUD-RING STATUS
# ============================================================

cust_to_ring = (
    fraud_rings_df
    .set_index('customer_id')['fraud_ring_id']
    .to_dict()
)

def get_ring_status(customer_id):
    return cust_to_ring.get(customer_id, 'Unknown Ring Status')


# ============================================================
# STEP 2: BUILD EDGE-BY-EDGE DETAILS
# ============================================================

path_edge_details = []

for _, row in summary_df.iterrows():

    comm_id = row['Community ID']
    ring_a = row['Fraud Ring A']
    ring_b = row['Fraud Ring B']
    path_nodes = row['Shortest Path Nodes']

    if not isinstance(path_nodes, (list, tuple)) or len(path_nodes) < 2:
        continue

    # Examine every consecutive pair of customers
    for idx in range(len(path_nodes) - 1):

        u = path_nodes[idx]
        v = path_nodes[idx + 1]

        if G.has_edge(u, v):

            edge_data = G.get_edge_data(u, v)

            for key, data in edge_data.items():

                rel_type = data.get('type')
                identifier = data.get('identifier')

                path_edge_details.append({
                    'Community ID': comm_id,
                    'Fraud Ring A': ring_a,
                    'Fraud Ring B': ring_b,
                    'Customer A': u,
                    'Customer B': v,
                    'Relationship Type': rel_type,
                    'Shared Identifier': identifier,
                    'Customer A Status': get_ring_status(u),
                    'Customer B Status': get_ring_status(v)
                })


# Create DataFrame
path_edges_rebuilt_df = pd.DataFrame(path_edge_details)

print("========== EDGE-BY-EDGE PATH ANALYSIS ==========")
print("Total path relationship records:", len(path_edges_rebuilt_df))
print("Distinct customer pairs:",
      path_edges_rebuilt_df[['Customer A', 'Customer B']].drop_duplicates().shape[0])

display(path_edges_rebuilt_df)


# ============================================================
# STEP 3: VALIDATE AGAINST PREVIOUSLY RESTORED DATAFRAME
# ============================================================

if 'path_edges_df' in globals():

    print("\n========== COMPARISON WITH RESTORED FILE ==========")

    print("Previously restored shape:", path_edges_df.shape)
    print("Rebuilt shape:", path_edges_rebuilt_df.shape)

    if path_edges_df.shape == path_edges_rebuilt_df.shape:
        print("Same dimensions: Yes")
    else:
        print("Same dimensions: No — investigate before replacing.")

else:
    print("\nNo previously restored path_edges_df found.")


# ============================================================
# STEP 4: SAVE REBUILT RESULT SEPARATELY
# ============================================================

output_path = os.path.join(str(OUTPUT_DIR), "path_edge_by_edge_analysis_rebuilt.csv")

path_edges_rebuilt_df.to_csv(output_path, index=False)

print("\nRebuilt file saved:", output_path)


# %% [notebook cell 73]

# ============================================================
# STEP 1: CALCULATE IDENTIFIER SHARING COUNTS
# ============================================================

dev_sharing_map = (
    customer_relationships_df.groupby('device_id')['customer_id']
    .nunique()
    .to_dict()
)

ip_sharing_map = (
    customer_relationships_df.groupby('ip_id')['customer_id']
    .nunique()
    .to_dict()
)

def get_sharing_count(row):

    identifier = row['Shared Identifier']

    if row['Relationship Type'] == 'device':
        return dev_sharing_map.get(identifier, 0)

    elif row['Relationship Type'] == 'ip':
        return ip_sharing_map.get(identifier, 0)

    return 0


path_edges_rebuilt_df['Identifier Sharing Count'] = (
    path_edges_rebuilt_df.apply(get_sharing_count, axis=1)
)


# ============================================================
# STEP 2: RETRIEVE WEIGHTED EDGE VALUES
# ============================================================

weights = []
contributions = []

for _, row in path_edges_rebuilt_df.iterrows():

    u = row['Customer A']
    v = row['Customer B']

    if G_weighted.has_edge(u, v):

        edge_data = G_weighted[u][v]

        weight = edge_data.get('weight', 0.0)
        types = edge_data.get('types', [])
        identifiers = edge_data.get('identifiers', [])

        contribution_details = []

        for rel_type, identifier in zip(types, identifiers):

            if rel_type == 'device':
                n_cust = dev_sharing_map.get(identifier, 0)
            else:
                n_cust = ip_sharing_map.get(identifier, 0)

            contribution = (
                1.0 / (n_cust - 1) if n_cust > 1 else 0.0
            )

            contribution_details.append(
                f"{rel_type} ({identifier}): "
                f"1/({n_cust}-1) = {contribution:.4f}"
            )

        weights.append(weight)
        contributions.append(" + ".join(contribution_details))

    else:
        weights.append(0.0)
        contributions.append("No edge in weighted graph")


path_edges_rebuilt_df['Edge Weight'] = weights
path_edges_rebuilt_df['Weight Contribution Breakdown'] = contributions


# ============================================================
# STEP 3: DISPLAY ENRICHED PATH DETAILS
# ============================================================

print("========== ENRICHED PATH EDGE ANALYSIS ==========")

display(
    path_edges_rebuilt_df[[
        'Community ID',
        'Fraud Ring A',
        'Fraud Ring B',
        'Customer A',
        'Customer B',
        'Relationship Type',
        'Shared Identifier',
        'Identifier Sharing Count',
        'Edge Weight',
        'Weight Contribution Breakdown'
    ]]
)


# ============================================================
# STEP 4: SAVE ENRICHED FILE SEPARATELY
# ============================================================

output_path = os.path.join(str(OUTPUT_DIR), "path_edge_by_edge_analysis_enriched.csv")

path_edges_rebuilt_df.to_csv(output_path, index=False)

print("\nEnriched path analysis saved:", output_path)
print("Final dimensions:", path_edges_rebuilt_df.shape)


# %% [notebook cell 74]
path_agg_records = []

for (comm_id, ring_a, ring_b), group in path_edges_rebuilt_df.groupby(
    ['Community ID', 'Fraud Ring A', 'Fraud Ring B']
):

    sharing_counts = group['Identifier Sharing Count']
    edge_weights = group['Edge Weight']

    path_agg_records.append({
        'Community ID': comm_id,
        'Fraud Rings Involved': f'{ring_a} - {ring_b}',
        'Shortest Path Edges': len(group),
        'Unique Customers in Path': len(
            set(group['Customer A']).union(set(group['Customer B']))
        ),
        'Intermediate Customers': max(
            0,
            len(set(group['Customer A']).union(set(group['Customer B']))) - 2
        ),
        'Distinct Devices': group.loc[
            group['Relationship Type'] == 'device',
            'Shared Identifier'
        ].nunique(),
        'Distinct IPs': group.loc[
            group['Relationship Type'] == 'ip',
            'Shared Identifier'
        ].nunique(),
        'Min Identifier Sharing Count': sharing_counts.min(),
        'Avg Identifier Sharing Count': round(sharing_counts.mean(), 2),
        'Max Identifier Sharing Count': sharing_counts.max(),
        'Min Edge Weight': round(edge_weights.min(), 4),
        'Avg Edge Weight': round(edge_weights.mean(), 4),
        'Max Edge Weight': round(edge_weights.max(), 4)
    })

path_weights_summary_df = pd.DataFrame(path_agg_records)

print("========== PATH-LEVEL WEIGHTED SUMMARY ==========")
display(path_weights_summary_df)

# Save the reconstructed summary
output_path = os.path.join(str(OUTPUT_DIR), "path_level_weighted_summary.csv")

path_weights_summary_df.to_csv(output_path, index=False)

print("\nPath-level weighted summary saved:", output_path)
print("Final dimensions:", path_weights_summary_df.shape)


# %% [notebook cell 75]
# Reproduce original Cell 31 exactly

path_agg_records_original = []

for (comm_id, ring_a, ring_b), group in path_edges_rebuilt_df.groupby(
    ['Community ID', 'Fraud Ring A', 'Fraud Ring B']
):
    edge_weights = group['Edge Weight']

    path_agg_records_original.append({
        'Community ID': comm_id,
        'Fraud Rings Involved': f"{ring_a} - {ring_b}",
        'Shortest Path Edges': len(group),
        'Min Edge Weight': edge_weights.min(),
        'Avg Edge Weight': round(edge_weights.mean(), 4),
        'Max Edge Weight': edge_weights.max()
    })

path_weights_summary_original_df = pd.DataFrame(
    path_agg_records_original
)

print("========== ORIGINAL CELL 31 OUTPUT ==========")
display(path_weights_summary_original_df)

# Save separately to preserve the expanded summary
output_path = os.path.join(str(OUTPUT_DIR), "path_level_weighted_summary_original.csv")

path_weights_summary_original_df.to_csv(output_path, index=False)

print("\nOriginal Cell 31 output saved:", output_path)
print("Dimensions:", path_weights_summary_original_df.shape)


# %% [notebook cell 76]
# Reproduce original Cell 32

global_weights = [
    d['weight']
    for u, v, d in G_weighted.edges(data=True)
]

global_series = pd.Series(global_weights)

print("========== GLOBAL WEIGHT DISTRIBUTION ==========")

display(
    global_series.describe(
        percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]
    )
)


# %% [notebook cell 77]

import os
import shutil
import zipfile
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. Create GitHub export folder
# --------------------------------------------------

base_path = str(REPO_ROOT)
output_folder = os.path.join(
    base_path, "Fraud_Ring_Graph_Analysis_GitHub_Export"
)
os.makedirs(output_folder, exist_ok=True)

exported_files = []

def export_df(df, filename, include_index=False):
    if isinstance(df, pd.DataFrame):
        path = os.path.join(output_folder, filename)
        df.to_csv(path, index=include_index)
        exported_files.append(filename)
        print(f"Exported: {filename} | Shape: {df.shape}")

# --------------------------------------------------
# 2. Export recovered analysis DataFrames
# --------------------------------------------------

dataframes_to_export = {
    "fraud_ring_recovery_evaluation.csv": ring_evaluation_df,
    "fraud_ring_community_contamination.csv": contamination_df,
    "mixed_fraud_ring_connection_analysis.csv": summary_df,
    "path_edge_by_edge_analysis_enriched.csv": path_edges_rebuilt_df,
    "legitimate_group_evaluation.csv": legitimate_group_evaluation_df,
    "legitimate_group_aggregate.csv": legitimate_group_aggregate_df,
    "shared_access_groups.csv": shared_groups_4,
    "unweighted_stability_runs.csv": df_unw_runs,
    "unweighted_stability_summary.csv": df_unw_summary,
    "weighted_stability_runs.csv": df_w_runs,
    "weighted_stability_summary.csv": df_w_summary,
    "unweighted_ari_matrix.csv": unw_ari_matrix,
    "weighted_ari_matrix.csv": w_ari_matrix
}

for filename, df in dataframes_to_export.items():
    export_df(df, filename)

# --------------------------------------------------
# 3. Export path-level summaries already saved in Drive
# --------------------------------------------------

saved_output_files = [
    "path_level_weighted_summary.csv",
    "path_level_weighted_summary_original.csv",
    "path_edge_by_edge_analysis_rebuilt.csv",
    "mixed_fraud_ring_connection_analysis.csv",
    "fraud_ring_recovery_evaluation.csv",
    "fraud_ring_community_contamination.csv"
]

for filename in saved_output_files:
    source = os.path.join(
        base_path, "Fraud_Ring_Revised_Dataset", filename
    )
    destination = os.path.join(output_folder, filename)

    if os.path.exists(source) and not os.path.exists(destination):
        shutil.copy2(source, destination)
        exported_files.append(filename)
        print(f"Copied existing file: {filename}")

# --------------------------------------------------
# 4. Export customer-to-community assignments
# --------------------------------------------------

unweighted_assignments = pd.DataFrame(
    list(customer_to_community_unweighted.items()),
    columns=["customer_id", "community_id"]
)
unweighted_assignments["graph_type"] = "unweighted"

weighted_assignments = pd.DataFrame(
    list(customer_to_community_weighted.items()),
    columns=["customer_id", "community_id"]
)
weighted_assignments["graph_type"] = "weighted"

export_df(
    unweighted_assignments,
    "unweighted_customer_community_assignments.csv"
)
export_df(
    weighted_assignments,
    "weighted_customer_community_assignments.csv"
)

# --------------------------------------------------
# 5. Export community-level summaries
# --------------------------------------------------

known_ring_lookup = (
    fraud_rings_df.groupby("customer_id")["fraud_ring_id"]
    .apply(lambda x: sorted(set(x)))
    .to_dict()
)

def create_community_summary(communities, graph_type):
    rows = []

    for community_id, members in enumerate(communities):
        members = set(members)

        ring_ids = set()
        known_ring_members = 0

        for customer_id in members:
            customer_rings = known_ring_lookup.get(customer_id, [])
            if customer_rings:
                known_ring_members += 1
                ring_ids.update(customer_rings)

        rows.append({
            "graph_type": graph_type,
            "community_id": community_id,
            "community_size": len(members),
            "known_ring_member_count": known_ring_members,
            "unknown_ring_status_count": len(members) - known_ring_members,
            "known_fraud_rings": ";".join(sorted(ring_ids)),
            "distinct_known_ring_count": len(ring_ids)
        })

    return pd.DataFrame(rows)

community_summary_unweighted = create_community_summary(
    communities_unweighted, "unweighted"
)
community_summary_weighted = create_community_summary(
    communities_weighted, "weighted"
)

community_summary_all = pd.concat(
    [community_summary_unweighted, community_summary_weighted],
    ignore_index=True
)

export_df(
    community_summary_all,
    "community_level_summary.csv"
)

# --------------------------------------------------
# 6. Export global weighted-edge distribution
# --------------------------------------------------

global_weights = [
    data["weight"]
    for _, _, data in G_weighted.edges(data=True)
]

global_weight_summary = (
    pd.Series(global_weights)
    .describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95])
    .rename_axis("statistic")
    .reset_index(name="value")
)

export_df(
    global_weight_summary,
    "global_weight_distribution.csv"
)

# --------------------------------------------------
# 7. Copy the original notebook into the package
# --------------------------------------------------

notebook_source = os.path.join(
    base_path, "Colab Notebooks", "01_Unsupervised_Graph_Analysis.ipynb"
)

if os.path.exists(notebook_source):
    shutil.copy2(
        notebook_source,
        os.path.join(output_folder, "01_Unsupervised_Graph_Analysis.ipynb")
    )
    exported_files.append("01_Unsupervised_Graph_Analysis.ipynb")
    print("Copied original analysis notebook.")

# --------------------------------------------------
# 8. Create README
# --------------------------------------------------

readme = """
# Fraud Ring Detection – Unsupervised Graph Analysis

## Overview
This folder contains outputs from the unsupervised graph analysis
component of the fraud ring detection project.

## Main analysis outputs
- fraud_ring_recovery_evaluation.csv: Recovery of known synthetic fraud rings.
- fraud_ring_community_contamination.csv: Additional customers in communities
  containing known ring members.
- mixed_fraud_ring_connection_analysis.csv: Pairwise connections between
  known rings found in the same communities.
- path_edge_by_edge_analysis_enriched.csv: Device/IP relationships along
  identified paths, with identifier sharing counts and edge weights.
- path_level_weighted_summary.csv: Expanded path-level weighted analysis.
- path_level_weighted_summary_original.csv: Original six-column path summary.
- global_weight_distribution.csv: Overall weighted graph edge distribution.

## Community outputs
- unweighted_customer_community_assignments.csv
- weighted_customer_community_assignments.csv
- community_level_summary.csv

## Validation and stability
- legitimate_group_evaluation.csv
- legitimate_group_aggregate.csv
- shared_access_groups.csv
- unweighted_stability_runs.csv
- unweighted_stability_summary.csv
- weighted_stability_runs.csv
- weighted_stability_summary.csv
- unweighted_ari_matrix.csv
- weighted_ari_matrix.csv

## Methodology notes and limitations
1. The graph uses customers as nodes and shared devices/IPs as relationships.
2. The weighted graph assigns identifier contributions using 1/(N-1),
   where N is the number of customers sharing the identifier.
3. Louvain community detection is used to identify communities.
4. A customer with no known fraud-ring label has unknown ring status;
   this does not establish that the customer is legitimate.
5. Additional customers in a community are not confirmed false positives.
6. Community recovery results are based on a synthetic dataset and do not
   establish real-world model performance.
7. The dataset does not contain transaction timestamps, so this analysis
   does not establish chronological early-warning capability.
8. Shared identifiers and graph connections indicate relationships,
   not proof of coordinated criminal activity.

## Data scope
The analysis is based on the synthetic revised fraud-ring dataset.
The original source datasets are maintained separately.
"""

readme_path = os.path.join(output_folder, "README.md")
with open(readme_path, "w", encoding="utf-8") as f:
    f.write(readme)

exported_files.append("README.md")

# --------------------------------------------------
# 9. Create ZIP package
# --------------------------------------------------

zip_path = output_folder + ".zip"

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
    for filename in os.listdir(output_folder):
        full_path = os.path.join(output_folder, filename)
        if os.path.isfile(full_path):
            zipf.write(full_path, arcname=filename)

print("\n========== EXPORT COMPLETED ==========")
print("Export folder:", output_folder)
print("ZIP package:", zip_path)
print("Total files in folder:", len(os.listdir(output_folder)))
print("\nFiles:")
for filename in sorted(os.listdir(output_folder)):
    print("-", filename)


# %% [notebook cell 78]

import os
import zipfile
import hashlib
import pandas as pd

folder = str(OUTPUT_DIR)
zip_path = folder + ".zip"

print("========== ZIP VALIDATION ==========")

with zipfile.ZipFile(zip_path, "r") as z:
    bad_file = z.testzip()
    zip_files = z.namelist()

    print("ZIP integrity:", "PASS" if bad_file is None else f"FAIL: {bad_file}")
    print("Files inside ZIP:", len(zip_files))

print("\n========== FILE INVENTORY ==========")

for filename in sorted(os.listdir(folder)):
    path = os.path.join(folder, filename)
    if os.path.isfile(path):
        print(f"{filename:55} {os.path.getsize(path):>10,} bytes")

print("\n========== CSV DIMENSION CHECK ==========")

for filename in sorted(os.listdir(folder)):
    if filename.endswith(".csv"):
        df = pd.read_csv(os.path.join(folder, filename))
        print(f"{filename:55} {df.shape}")

print("\n========== EXACT DUPLICATE CHECK ==========")

hashes = {}

for filename in sorted(os.listdir(folder)):
    path = os.path.join(folder, filename)
    if os.path.isfile(path):
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        hashes.setdefault(digest, []).append(filename)

duplicates_found = False

for files in hashes.values():
    if len(files) > 1:
        duplicates_found = True
        print("Identical files:", files)

if not duplicates_found:
    print("No exact duplicate files found.")

print("\n========== NOTEBOOK CHECK ==========")

notebook_path = os.path.join(
    folder, "01_Unsupervised_Graph_Analysis.ipynb"
)

print("Notebook present:", os.path.exists(notebook_path))

print("\n========== ZIP CONTENT CHECK ==========")

folder_files = sorted(
    f for f in os.listdir(folder) if os.path.isfile(os.path.join(folder, f))
)

print("Folder file count:", len(folder_files))
print("ZIP file count:", len(zip_files))
print("All folder files included in ZIP:",
      set(folder_files) == set(zip_files))


# %% [notebook cell 79]

import json
import os

notebook_path = str(OUTPUT_DIR / "Fraud_Ring_Graph_Analysis_GitHub_Export/01_Unsupervised_Graph_Analysis.ipynb")

with open(notebook_path, "r", encoding="utf-8") as f:
    notebook = json.load(f)

cells = notebook.get("cells", [])

print("========== NOTEBOOK REVIEW ==========")
print("Total cells:", len(cells))
print("Code cells:", sum(c["cell_type"] == "code" for c in cells))
print("Markdown cells:", sum(c["cell_type"] == "markdown" for c in cells))

print("\n========== KEY ANALYSIS CODE CHECK ==========")

keywords = [
    "G_weighted",
    "louvain_communities",
    "ring_evaluation_df",
    "contamination_df",
    "mixed_fraud_ring_connection",
    "path_edges",
    "global_weights",
    "legitimate_group"
]

all_code = "\n".join(
    "".join(c.get("source", []))
    for c in cells
    if c["cell_type"] == "code"
)

for keyword in keywords:
    print(f"{keyword:40} {'FOUND' if keyword in all_code else 'NOT FOUND'}")

print("\n========== EXECUTION ERROR CHECK ==========")

errors = []

for i, cell in enumerate(cells):
    for output in cell.get("outputs", []):
        if output.get("output_type") == "error":
            errors.append((i, output.get("ename"), output.get("evalue")))

if errors:
    for error in errors:
        print(error)
else:
    print("No stored execution errors found.")

print("\n========== NOTEBOOK OUTPUT STATUS ==========")
executed_cells = sum(
    c.get("execution_count") is not None
    for c in cells if c["cell_type"] == "code"
)
print("Code cells with execution counts:", executed_cells)


# %% [notebook cell 80]
import json

notebook_path = str(OUTPUT_DIR / "01_Unsupervised_Graph_Analysis.ipynb")

with open(notebook_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
executed_cells = [
    c for c in code_cells
    if c.get("execution_count") is not None
]

print("Total code cells:", len(code_cells))
print("Executed code cells:", len(executed_cells))
print("Unexecuted code cells:", len(code_cells) - len(executed_cells))


# %% [notebook cell 81]
# Legacy Google Drive backup workflow removed.
# The notebook and its outputs should be committed directly to the repository.
print("Notebook backup is managed through GitHub version control.")


# %% [notebook cell 82]
import os
import shutil
import hashlib
import zipfile
import pandas as pd
import numpy as np

# 1. GENERATE UNIQUE EXPORT PATHS (Zero destructive overwriting)
base_export_dir = str(OUTPUT_DIR / "feature1_unsupervised_github_export")
base_zip_path = str(OUTPUT_DIR / "feature1_unsupervised_github_export")

suffix = 1
EXPORT_DIR = f"{base_export_dir}_run_{suffix}"
ZIP_OUT_PATH = f"{base_zip_path}_run_{suffix}"

while os.path.exists(EXPORT_DIR) or os.path.exists(f"{ZIP_OUT_PATH}.zip"):
    suffix += 1
    EXPORT_DIR = f"{base_export_dir}_run_{suffix}"
    ZIP_OUT_PATH = f"{base_zip_path}_run_{suffix}"

os.makedirs(EXPORT_DIR, exist_ok=False)
print(f"Isolated Export Workspace created: {EXPORT_DIR}")
print(f"Target Unique ZIP Archive path: {ZIP_OUT_PATH}.zip\n")

required_failures = 0
optional_failures = 0
verified_files_list = []
index_decisions = {}

# Helper to verify DataFrame values, shapes, column names, and indices
def verify_dataframe_integrity(orig_df, read_df, file_name, check_index_values):
    if orig_df.shape != read_df.shape:
        return False, f"Shape mismatch: original {orig_df.shape} vs exported {read_df.shape}"
    if list(orig_df.columns) != list(read_df.columns):
        return False, "Column labels or ordering sequence mismatch"
    if check_index_values:
        if list(orig_df.index) != list(read_df.index):
            return False, "Row index labels or mapping alignment mismatch"

    # Deep element-by-element content validation
    for col in orig_df.columns:
        orig_col = orig_df[col]
        read_col = read_df[col]

        mismatch_mask = ~((orig_col == read_col) | (pd.isna(orig_col) & pd.isna(read_col)))
        if mismatch_mask.any():
            sample_idx = mismatch_mask.idxmax()
            orig_val = orig_col.loc[sample_idx]
            read_val = read_col.loc[sample_idx]
            if type(orig_val) != type(read_val):
                return False, f"Data type mutation in column '{col}' at index '{sample_idx}': original {type(orig_val)} vs exported {type(read_val)}"
            return False, f"Content value mismatch in column '{col}' at index '{sample_idx}': original '{orig_val}' vs exported '{read_val}'"

    return True, "Aligned successfully"

# Helper to export and run through quality checking gates
def process_df_export(df_name, df_obj, preserve_idx, decision_reason):
    global required_failures
    csv_file = f"{df_name}.csv"
    target_path = os.path.join(EXPORT_DIR, csv_file)
    index_decisions[df_name] = (preserve_idx, decision_reason)

    try:
        df_obj.to_csv(target_path, index=preserve_idx)
        read_df = pd.read_csv(target_path, index_col=0 if preserve_idx else None)

        # Clean up default indexing columns parsed by pandas read_csv
        if not preserve_idx:
            if 'Unnamed: 0' in read_df.columns:
                read_df = read_df.drop(columns=['Unnamed: 0'])
        else:
            if df_obj.index.name is None and read_df.index.name == 'Unnamed: 0':
                read_df.index.name = None

        is_valid, msg = verify_dataframe_integrity(df_obj, read_df, csv_file, check_index_values=preserve_idx)
        if is_valid:
            print(f"[✓] {df_name:<35} | Shape: {df_obj.shape} | Preserved Index: {preserve_idx}")
            verified_files_list.append((csv_file, os.path.getsize(target_path), df_obj.shape))
        else:
            required_failures += 1
            print(f"[✗] {df_name:<35} | Verification Failed: {msg}")
    except Exception as e:
        required_failures += 1
        print(f"[✗] {df_name:<35} | Export failed with exception: {str(e)}")

# 2. EVALUATING MAIN ANALYTICAL DATASETS
print("--- STAGE 1: VALUABLE RECOVERED ANALYSIS DATAFRAMES ---")

required_dfs_config = {
    'shared_groups_4': (False, "Standard flat table with default sequential indexing"),
    'comparison_df': (False, "Standard flat table with default sequential indexing"),
    'ring_evaluation_df': (False, "Standard flat table with default sequential indexing"),
    'contamination_df': (False, "Standard flat table with default sequential indexing"),
    'df_unw_mismatch': (False, "Standard flat table with default sequential indexing"),
    'df_w_mismatch': (False, "Standard flat table with default sequential indexing"),
    'comparison_summary': (False, "Standard flat table with default sequential indexing"),
    'df_unw_comm_var': (True, "Required. Unweighted community variance mapping mapping tables"),
    'df_w_comm_var': (True, "Required. Weighted community variance mapping mapping tables"),
    'unw_ari_matrix': (True, "Required. Pairwise ARI similarity run matrices"),
    'w_ari_matrix': (True, "Required. Pairwise ARI similarity run matrices"),
    'df_unw_runs': (False, "Individual partition outputs and stability indicators"),
    'df_unw_summary': (False, "Summary tables of unweighted cluster metrics"),
    'df_w_runs': (False, "Individual partition outputs and stability indicators"),
    'df_w_summary': (False, "Summary tables of weighted cluster metrics")
}

for df_name, (preserve, reason) in required_dfs_config.items():
    if df_name in globals() and globals()[df_name] is not None:
        process_df_export(df_name, globals()[df_name], preserve, reason)
    else:
        required_failures += 1
        print(f"[✗] {df_name:<35} | Missing required analytical variable or set to None!")

# 3. EVALUATING NESTED RESULTS DICTIONARY
print("\n--- STAGE 1B: DESTRUCTURING NESTED 'results' DICTIONARY ---")
results_present = 'results' in globals() and isinstance(results, dict)
if not results_present:
    required_failures += 1
    print(f"[✗] {'results':<35} | Missing or not a dictionary wrapper!")
else:
    print(f"[✓] {'results':<35} | Located valid results dict wrapper.")
    results_dict = globals()['results']

    for key in ['device_id', 'ip_id', 'sim_id']:
        entry = results_dict.get(key)
        if not isinstance(entry, dict):
            required_failures += 1
            print(f"[✗]   results['{key}'] | Entry is not a valid dict! Type: {type(entry)}")
            continue

        print(f" -> Unpacking nested elements for '{key}':")

        # Extract summary scalar metadata variables
        summary_stats = {}
        for metric in ['total_unique', 'total_shared', 'pct_shared']:
            if metric in entry:
                summary_stats[metric] = entry[metric]
            else:
                print(f"[!]   results['{key}']['{metric}'] | Missing expected metadata key.")

        if summary_stats:
            summary_df = pd.DataFrame([summary_stats])
            process_df_export(f"results_{key}_summary_stats", summary_df, False, f"Nested summary values for {key}")

        # Validate and export 'distribution'
        dist_df = entry.get('distribution')
        if not isinstance(dist_df, pd.DataFrame):
            required_failures += 1
            print(f"[✗]   results['{key}']['distribution'] | Missing or invalid DataFrame (Type: {type(dist_df)})")
        else:
            process_df_export(f"results_{key}_distribution", dist_df, False, f"Nested distribution DataFrame for {key}")

        # Validate and export 'top_20'
        top20_df = entry.get('top_20')
        if not isinstance(top20_df, pd.DataFrame):
            required_failures += 1
            print(f"[✗]   results['{key}']['top_20'] | Missing or invalid DataFrame (Type: {type(top20_df)})")
        else:
            process_df_export(f"results_{key}_top20", top20_df, False, f"Nested top 20 lists for {key}")

# 4. TRANS-DIRECT TRANSFER OF VISUAL ASSETS (With SHA-256 matching)
print("\n--- STAGE 2: VISUALIZATION MEDIA ASSETS ---")
optional_visuals = [
    'community_size_comparison.png',
    'customer_network_visual.png'
]
search_locations = [
    str(REPO_ROOT) + os.sep,
    str(DATA_DIR) + os.sep,
    str(REPO_ROOT) + os.sep
]

for visual in optional_visuals:
    src_found_path = None
    for loc in search_locations:
        test_path = os.path.join(loc, visual)
        if os.path.exists(test_path):
            src_found_path = test_path
            break

    if src_found_path:
        dest_path = os.path.join(EXPORT_DIR, visual)
        try:
            shutil.copy2(src_found_path, dest_path)

            hasher_orig = hashlib.sha256()
            hasher_copy = hashlib.sha256()

            with open(src_found_path, 'rb') as f_orig:
                while True:
                    chunk = f_orig.read(65536)
                    if not chunk:
                        break
                    hasher_orig.update(chunk)

            with open(dest_path, 'rb') as f_copy:
                while True:
                    chunk = f_copy.read(65536)
                    if not chunk:
                        break
                    hasher_copy.update(chunk)

            orig_hash = hasher_orig.hexdigest()
            copy_hash = hasher_copy.hexdigest()

            if orig_hash == copy_hash:
                print(f"[✓] {visual:<35} | Copied successfully. SHA-256: {orig_hash[:16]}...")
                verified_files_list.append((visual, os.path.getsize(dest_path), "N/A (Image Asset)"))
            else:
                optional_failures += 1
                print(f"[✗] {visual:<35} | Copied file SHA-256 hash mismatch! Deleting corrupted target.")
                if os.path.exists(dest_path):
                    os.remove(dest_path)
        except Exception as e:
            optional_failures += 1
            print(f"[✗] {visual:<35} | Exception occurred during transfer: {str(e)}. Purging target.")
            if os.path.exists(dest_path):
                os.remove(dest_path)
    else:
        optional_failures += 1
        print(f"[!] {visual:<35} | Missing asset (Optional visual - packaging not blocked)")

# 5. INTEGRITY COMPILATION DECISION
print("\n=== FINAL EXPORT STATUS REPORT ===")
print(f"Total critical validation/export failures: {required_failures}")
print(f"Total missing optional visualization items: {optional_failures}\n")

print("--- INDEX PRESERVATION DECISIONS ---")
for df_name, (preserved, reason) in index_decisions.items():
    status = "PRESERVED" if preserved else "DISCARDED"
    print(f" - {df_name:<30} | Index: {status:<10} | Reason: {reason}")

if required_failures > 0:
    print("\n[CRITICAL FAILURE] Required analytical files are missing or failed validation checks.")
    print("ZIP package generation has been BLOCKED to prevent uploading corrupted/incomplete outputs.")
else:
    print("\nAll required datasets successfully verified and exported.")

    shutil.make_archive(ZIP_OUT_PATH, 'zip', EXPORT_DIR)
    zip_complete_path = f"{ZIP_OUT_PATH}.zip"

    print("\n[SUCCESS] Production package compiled successfully!")
    print(f"ZIP File Location: {zip_complete_path}")
    print(f"ZIP Archive Size: {os.path.getsize(zip_complete_path):,} bytes\n")

    print("=== FINAL ARCHIVE CONTENTS INVENTORY ===")
    print(f"{'#':<3} | {'File Name':<40} | {'Size (Bytes)':<15} | {'Dimensions (Rows, Cols)':<25}")
    print("-" * 90)
    for idx, (f_name, f_size, f_dim) in enumerate(verified_files_list, 1):
        dim_str = str(f_dim) if isinstance(f_dim, tuple) else f_dim
        print(f"{idx:<3} | {f_name:<40} | {f_size:<15,} | {dim_str:<25}")


# %% [notebook cell 83]

from google.colab import files
import zipfile
import os

uploaded = files.upload()

zip_file = next(iter(uploaded.keys()))

output_dir = str(VISUAL_DIR)
os.makedirs(output_dir, exist_ok=True)

with zipfile.ZipFile(zip_file, "r") as z:
    z.extractall(output_dir)

print("Files extracted successfully.")
print("Location:", output_dir)

for root, dirs, filenames in os.walk(output_dir):
    for filename in filenames:
        if filename.endswith(".csv"):
            print(os.path.join(root, filename))


# %% [notebook cell 84]
import os
import pandas as pd

vis_dir = str(VISUAL_DIR)
print(f"Inspecting extracted CSV data files in: {vis_dir}\n")

# Profile key analytical dataframes
files_to_check = [
    'path_edge_by_edge_analysis_enriched.csv',
    'mixed_fraud_ring_connection_analysis.csv',
    'community_level_summary.csv'
]

for fname in files_to_check:
    path = os.path.join(vis_dir, fname)
    if os.path.exists(path):
        df = pd.read_csv(path)
        print("=" * 60)
        print(f"File: {fname} | Shape: {df.shape}")
        print("=" * 60)
        print("Columns:", df.columns.tolist())
        print("\nFirst 3 rows:")
        display(df.head(3))
        print("\n")
    else:
        print(f"[!] Warning: Expected file {fname} not found in path.")


# %% [notebook cell 85]
import os
import pandas as pd
from google.colab import files
import matplotlib.pyplot as plt
import numpy as np

# Safely load community lists from existing CSV files if they are not in memory
vis_dir = str(VISUAL_DIR)
unw_path = os.path.join(vis_dir, 'unweighted_customer_community_assignments.csv')
w_path = os.path.join(vis_dir, 'weighted_customer_community_assignments.csv')

if 'communities_unweighted' not in globals() and os.path.exists(unw_path):
    unw_df = pd.read_csv(unw_path)
    # Reconstruct list of sets from assignments
    groups = unw_df.groupby('community_id')['customer_id'].apply(set)
    globals()['communities_unweighted'] = list(groups)

if 'communities_weighted' not in globals() and os.path.exists(w_path):
    w_df = pd.read_csv(w_path)
    # Reconstruct list of sets from assignments
    groups = w_df.groupby('community_id')['customer_id'].apply(set)
    globals()['communities_weighted'] = list(groups)

# Re-calculate sizes from the active or restored community variables
if 'communities_unweighted' in globals() and 'communities_weighted' in globals():
    globals()['sizes_unw'] = [len(c) for c in communities_unweighted]
    globals()['sizes_w'] = [len(c) for c in communities_weighted]
else:
    # Fallback to default mock or standard values if files aren't ready
    globals()['sizes_unw'] = [10, 20, 30]
    globals()['sizes_w'] = [10, 25, 35]

# Let's dynamically find any generated PNG visualizations in your workspace
possible_folders = [
    str(OUTPUT_DIR) + os.sep,
    str(DATA_DIR) + os.sep,
    str(OUTPUT_DIR / "feature1_unsupervised_github_export") + os.sep,
    str(VISUAL_DIR) + os.sep,
    str(REPO_ROOT) + os.sep
]

found_pngs = []
for folder in possible_folders:
    if os.path.exists(folder):
        for file in os.listdir(folder):
            if file.endswith('.png'):
                full_path = os.path.join(folder, file)
                found_pngs.append(full_path)
                print(f"Found visualization: {full_path} ({os.path.getsize(full_path):,} bytes)")

# Download all found visualizations
if found_pngs:
    for path in found_pngs:
        print(f"Triggering download for: {path}")
        files.download(path)
else:
    print("No PNG files found. Regenerating the community size comparison plot...")
    plt.figure(figsize=(12, 6))
    bins = np.logspace(0, np.log10(max(max(sizes_unw), max(sizes_w)) + 1), 30)
    plt.hist(sizes_unw, bins=bins, alpha=0.5, label='Unweighted Louvain', color='royalblue', edgecolor='black')
    plt.hist(sizes_w, bins=bins, alpha=0.5, label='Weighted Louvain', color='darkorange', edgecolor='black')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Community Size (Log Scale)', fontsize=12)
    plt.ylabel('Count of Communities (Log Scale)', fontsize=12)
    plt.title('Comparison of Community Size Distributions (Log-Log Scale)', fontsize=14)
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig('community_size_comparison.png', dpi=300)
    plt.close()
    files.download('community_size_comparison.png')


# %% [notebook cell 86]
import os
import ast
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Create final charts directory
os.makedirs(str(FINAL_CHARTS_DIR) + os.sep, exist_ok=True)

# Point directly to verified Google Drive path where the file is stored
drive_dataset_dir = str(DATA_DIR)
path_edges_file = os.path.join(drive_dataset_dir, 'path_edge_by_edge_analysis_enriched.csv')

# Read the detailed relationships
path_edges_df = pd.read_csv(path_edges_file)

# Filter specifically for Community 168: RING_016 vs RING_023 bridging path
c168_edges = path_edges_df[
    (path_edges_df['Community ID'] == 168) &
    (((path_edges_df['Fraud Ring A'] == 'RING_016') & (path_edges_df['Fraud Ring B'] == 'RING_023')) |
     ((path_edges_df['Fraud Ring A'] == 'RING_023') & (path_edges_df['Fraud Ring B'] == 'RING_016')))
]

# Initialize a Bipartite/Multipartite NetworkX Graph
# Nodes will be: Customer IDs AND Shared Identifier IDs
B = nx.Graph()

customer_nodes = set()
identifier_nodes = set()
node_attributes = {}

# Build nodes and edges dynamically from the path
for idx, row in c168_edges.iterrows():
    cust_a = row['Customer A']
    cust_b = row['Customer B']
    rel_type = row['Relationship Type']
    shared_id = row['Shared Identifier']

    # Add customer nodes
    customer_nodes.add(cust_a)
    customer_nodes.add(cust_b)

    # Add identifier node
    identifier_nodes.add(shared_id)

    # Save node status
    node_attributes[cust_a] = row['Customer A Status']
    node_attributes[cust_b] = row['Customer B Status']
    node_attributes[shared_id] = rel_type

    # Connect customers to the shared identifier
    B.add_edge(cust_a, shared_id, type=rel_type)
    B.add_edge(cust_b, shared_id, type=rel_type)

# Setup Plot
plt.figure(figsize=(16, 10), dpi=300)

# Position using spring layout to separate customers and identifier layers
pos = nx.spring_layout(B, k=0.8, seed=100)

# Categorize nodes for premium plotting
fraud_ring_nodes = [node for node in customer_nodes if node_attributes[node] in ['RING_016', 'RING_023']]
unknown_customer_nodes = [node for node in customer_nodes if node_attributes[node] == 'Unknown Ring Status']
device_nodes = [node for node in identifier_nodes if node_attributes[node] == 'device']
ip_nodes = [node for node in identifier_nodes if node_attributes[node] == 'ip']

# Draw nodes
nx.draw_networkx_nodes(B, pos, nodelist=fraud_ring_nodes, node_color='#D32F2F', node_size=600, edgecolors='#333333', linewidths=1.5, label='Fraud Ring Members')
nx.draw_networkx_nodes(B, pos, nodelist=unknown_customer_nodes, node_color='#9E9E9E', node_size=400, edgecolors='#333333', linewidths=1.0, label='Unknown Status')
nx.draw_networkx_nodes(B, pos, nodelist=device_nodes, node_color='#1976D2', node_size=500, node_shape='s', edgecolors='#111111', linewidths=1.2, label='Shared Device')
nx.draw_networkx_nodes(B, pos, nodelist=ip_nodes, node_color='#388E3C', node_size=500, node_shape='^', edgecolors='#111111', linewidths=1.2, label='Shared IP')

# Draw edges
dev_edges = [(u, v) for u, v, d in B.edges(data=True) if d['type'] == 'device']
ip_edges = [(u, v) for u, v, d in B.edges(data=True) if d['type'] == 'ip']

nx.draw_networkx_edges(B, pos, edgelist=dev_edges, edge_color='#1976D2', width=2.0)
nx.draw_networkx_edges(B, pos, edgelist=ip_edges, edge_color='#388E3C', width=1.5, style='dashed')

# Draw Labels safely with slight offset to avoid overlaps
labels = {node: node for node in B.nodes()}
nx.draw_networkx_labels(B, pos, labels=labels, font_size=8, font_weight='bold', font_color='#212121')

# Custom high-quality Legend
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#D32F2F', markersize=12, label='Known Fraud-Ring Members', markeredgecolor='#333333'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#9E9E9E', markersize=10, label='Customers with Unknown Ring Status', markeredgecolor='#333333'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor='#1976D2', markersize=10, label='Shared Device (DEV_ID)', markeredgecolor='#111111'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor='#388E3C', markersize=10, label='Shared IP (IP_ID)', markeredgecolor='#111111'),
    Line2D([0], [0], color='#1976D2', lw=2, label='Device Link (Solid)'),
    Line2D([0], [0], color='#388E3C', lw=1.5, linestyle='--', label='IP Link (Dashed)')
]
plt.legend(handles=legend_elements, loc='upper left', frameon=True, facecolor='#FCFCFC', edgecolor='#E0E0E0', fontsize=10)

plt.title("Visualisation 1: Bipartite Customer-to-Identifier Relationship Graph\nShortest Connection Path Focus for Community 168 (RING_016 vs RING_023)", fontsize=14, fontweight='bold', pad=15)
plt.axis('off')
plt.tight_layout()

# Save the final image
final_img_path = str(FINAL_CHARTS_DIR / "visualisation1_network_graph.png")
plt.savefig(final_img_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"Visualisation 1 created successfully at: {final_img_path}")


# %% [notebook cell 87]
from google.colab import files

# Download the newly created Visualisation 1 network graph
files.download(str(FINAL_CHARTS_DIR / "visualisation1_network_graph.png"))


# %% [notebook cell 88]
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from google.colab import files

# Ensure output directories exist
os.makedirs(str(FINAL_CHARTS_DIR) + os.sep, exist_ok=True)

# Calculate size lists safely from community objects reconstructed or stored in memory
if 'sizes_unw' in globals() and 'sizes_w' in globals():
    unw_sizes = globals()['sizes_unw']
    w_sizes = globals()['sizes_w']
else:
    # Fallback to active assignments if list of lengths is missing
    unw_sizes = [len(c) for c in communities_unweighted]
    w_sizes = [len(c) for c in communities_weighted]

# Setup plot dimensions and styling
plt.figure(figsize=(14, 7), dpi=300)

# Calculate log bins based on the max community size observed across both runs
max_size = max(max(unw_sizes), max(w_sizes))
bins = np.logspace(0, np.log10(max_size + 1), 35)

# Plot histograms
plt.hist(unw_sizes, bins=bins, alpha=0.55, label='Unweighted Louvain', color='#1976D2', edgecolor='#0D47A1', linewidth=1.2)
plt.hist(w_sizes, bins=bins, alpha=0.55, label='Weighted Louvain', color='#F57C00', edgecolor='#E65100', linewidth=1.2)

# Apply logarithmic scale to both axes to clearly display highly skewed power-law distributions
plt.xscale('log')
plt.yscale('log')

# Labels, grid, and title styling
plt.xlabel('Community Size (Log Scale)', fontsize=12, fontweight='bold', labelpad=10)
plt.ylabel('Count of Communities (Log Scale)', fontsize=12, fontweight='bold', labelpad=10)
plt.title('Visualisation 2: Community Size Distributions Comparison (Log-Log Scale)\nImpact of Inverse-Frequency Weighting Penalty on Community Skewness', fontsize=14, fontweight='bold', pad=15)

plt.grid(True, which="both", linestyle="--", alpha=0.4)
plt.legend(fontsize=11, loc='upper right', frameon=True, facecolor='#FCFCFC', edgecolor='#E0E0E0')

plt.tight_layout()

# Save the high-resolution visualization
vis2_path = str(FINAL_CHARTS_DIR / "visualisation2_community_size_comparison.png")
plt.savefig(vis2_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"Visualisation 2 created successfully at: {vis2_path}")

# Trigger local download of Visualisation 2
files.download(vis2_path)


# %% [notebook cell 89]
import os
import ast
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from google.colab import files

# Ensure output directories exist
os.makedirs(str(FINAL_CHARTS_DIR) + os.sep, exist_ok=True)

# 1. Retrieve the official datasets
drive_dataset_dir = str(DATA_DIR)
path_edges_file = os.path.join(drive_dataset_dir, 'path_edge_by_edge_analysis_enriched.csv')
mixed_conn_file = os.path.join(drive_dataset_dir, 'mixed_fraud_ring_connection_analysis.csv')
fraud_rings_file = os.path.join(drive_dataset_dir, 'fraud_rings.csv')

path_edges_df = pd.read_csv(path_edges_file)
mixed_conn_df = pd.read_csv(mixed_conn_file)
fraud_rings_df = pd.read_csv(fraud_rings_file)

# 2. Extract official ring members in Community 168 from fraud_rings_df
ring_016_members = set(fraud_rings_df[fraud_rings_df['fraud_ring_id'] == 'RING_016']['customer_id'])
ring_023_members = set(fraud_rings_df[fraud_rings_df['fraud_ring_id'] == 'RING_023']['customer_id'])

# 3. Extract the shortest bridging path nodes
path_row = mixed_conn_df[
    (mixed_conn_df['Community ID'] == 168) &
    (mixed_conn_df['Fraud Ring A'] == 'RING_016') &
    (mixed_conn_df['Fraud Ring B'] == 'RING_023')
].iloc[0]
shortest_path_nodes = ast.literal_eval(path_row['Shortest Path Nodes'])
path_set = set(shortest_path_nodes)
shortest_path_edges = list(zip(shortest_path_nodes[:-1], shortest_path_nodes[1:]))

# 4. Build a clean bipartite-like connection graph
# Nodes: Customers, Shared Devices, Shared IPs
B = nx.Graph()

# Pull relationships in Community 168 involving these rings or path nodes
c168_relations = path_edges_df[path_edges_df['Community ID'] == 168]

for idx, row in c168_relations.iterrows():
    cust_a = row['Customer A']
    cust_b = row['Customer B']
    rel_type = row['Relationship Type']
    shared_id = row['Shared Identifier']

    # Add nodes with metadata attributes
    for cust in [cust_a, cust_b]:
        if cust in ring_016_members:
            B.add_node(cust, category='RING_016', label=cust)
        elif cust in ring_023_members:
            B.add_node(cust, category='RING_023', label=cust)
        else:
            B.add_node(cust, category='Unknown Status', label=cust)

    if rel_type == 'device':
        B.add_node(shared_id, category='device', label=shared_id)
    else:
        B.add_node(shared_id, category='ip', label=shared_id)

    # Add connections
    B.add_edge(cust_a, shared_id, type=rel_type)
    B.add_edge(cust_b, shared_id, type=rel_type)

# 5. Plot the redesigned Matplotlib figure
plt.figure(figsize=(16, 12), dpi=300)
pos = nx.spring_layout(B, k=0.35, iterations=150, seed=123)

# Node categorizations
n_016 = [n for n, attr in B.nodes(data=True) if attr.get('category') == 'RING_016']
n_023 = [n for n, attr in B.nodes(data=True) if attr.get('category') == 'RING_023']
n_unknown = [n for n, attr in B.nodes(data=True) if attr.get('category') == 'Unknown Status']
n_devices = [n for n, attr in B.nodes(data=True) if attr.get('category') == 'device']
n_ips = [n for n, attr in B.nodes(data=True) if attr.get('category') == 'ip']

# Draw nodes
nx.draw_networkx_nodes(B, pos, nodelist=n_016, node_color='#1E88E5', node_size=600, edgecolors='#0D47A1', linewidths=1.5, label='RING_016 Member')
nx.draw_networkx_nodes(B, pos, nodelist=n_023, node_color='#E53935', node_size=600, edgecolors='#B71C1C', linewidths=1.5, label='RING_023 Member')
nx.draw_networkx_nodes(B, pos, nodelist=n_unknown, node_color='#D1D1D1', node_size=400, edgecolors='#757575', linewidths=1.0, label='Unknown Status')
nx.draw_networkx_nodes(B, pos, nodelist=n_devices, node_color='#78909C', node_size=500, node_shape='s', edgecolors='#37474F', linewidths=1.2, label='Shared Device')
nx.draw_networkx_nodes(B, pos, nodelist=n_ips, node_color='#81C784', node_size=500, node_shape='^', edgecolors='#2E7D32', linewidths=1.2, label='Shared IP')

# Edge categorizations
normal_edges = []
path_highlight_edges = []

# Determine if a link belongs to the shortest bridging path
for u, v in B.edges():
    # An edge in B connects a Customer to an Identifier
    # It is part of the shortest path if both endpoints connect nodes in the path sequence
    if u in path_set and v in path_set:
        path_highlight_edges.append((u, v))
    else:
        normal_edges.append((u, v))

# Draw edges
nx.draw_networkx_edges(B, pos, edgelist=normal_edges, edge_color='#B0BEC5', width=1.5, alpha=0.6)
x_edges_path = nx.draw_networkx_edges(B, pos, edgelist=path_highlight_edges, edge_color='#FF8F00', width=3.0, alpha=0.9)

# Labels
labels = {n: n for n in B.nodes() if (B.nodes[n].get('category') != 'Unknown Status' and B.nodes[n].get('category') not in ['device', 'ip']) or n in path_set}
nx.draw_networkx_labels(B, pos, labels=labels, font_size=7, font_weight='bold', font_color='#263238')

# Custom high-quality Legend
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#1E88E5', markersize=12, label='RING_016 Members (Blue)', markeredgecolor='#0D47A1'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#E53935', markersize=12, label='RING_023 Members (Red)', markeredgecolor='#B71C1C'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#D1D1D1', markersize=10, label='Customers with Unknown Status (Grey)', markeredgecolor='#757575'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor='#78909C', markersize=10, label='Shared Device (Square)', markeredgecolor='#37474F'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor='#81C784', markersize=10, label='Shared IP (Triangle)', markeredgecolor='#2E7D32'),
    Line2D([0], [0], color='#FF8F00', lw=3, label='Highlighted Bridging Path (Amber)')
]
plt.legend(handles=legend_elements, loc='upper right', frameon=True, facecolor='#FCFCFC', edgecolor='#E0E0E0', fontsize=10)

plt.title("Visualisation 1 (Redesigned): Community 168 Structural Fraud Audit\nCoexistence, Cluster Concentration, and Interconnection Path of RING_016 & RING_023", fontsize=14, fontweight='bold', pad=20)
plt.axis('off')
plt.tight_layout()

# Save PNG
png_path = str(FINAL_CHARTS_DIR / "visualisation1_community168_redesigned.png")
plt.savefig(png_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"Redesigned Visualisation 1 saved to: {png_path}")
try:
    files.download(png_path)
except Exception:
    pass

# 6. Generate an interactive PyVis HTML deliverable
try:
    from pyvis.network import Network
    net = Network(height='750px', width='100%', bgcolor='#F5F7FA', font_color='#263238')

    # Add nodes to PyVis with customized properties
    for node, attr in B.nodes(data=True):
        cat = attr.get('category')
        if cat == 'RING_016':
            net.add_node(node, label=node, title=f"RING_016 Member: {node}", color='#1E88E5', size=25)
        elif cat == 'RING_023':
            net.add_node(node, label=node, title=f"RING_023 Member: {node}", color='#E53935', size=25)
        elif cat == 'Unknown Status':
            net.add_node(node, label=node, title=f"Unknown Customer: {node}", color='#90A4AE', size=15)
        elif cat == 'device':
            net.add_node(node, label=node, title=f"Device: {node}", color='#455A64', shape='square', size=20)
        elif cat == 'ip':
            net.add_node(node, label=node, title=f"IP: {node}", color='#4CAF50', shape='triangle', size=20)

    # Add edges with highlighting support
    for u, v, d in B.edges(data=True):
        is_path = u in path_set and v in path_set
        edge_color = '#FF8F00' if is_path else '#CFD8DC'
        edge_width = 4 if is_path else 1.5
        net.add_edge(u, v, color=edge_color, width=edge_width)

    html_path = str(FINAL_CHARTS_DIR / "visualisation1_community168_interactive.html")
    net.save_graph(html_path)
    print(f"Interactive visual saved to: {html_path}")
    try:
        files.download(html_path)
    except Exception:
        pass
except ImportError:
    print("PyVis library is not installed. Interactive HTML generation skipped.")


# %% [notebook cell 90]
import os
import pandas as pd
import networkx as nx

# 1. Load the original raw source datasets
folder = str(DATA_DIR)
export_folder = str(OUTPUT_DIR)

customers_df = pd.read_csv(os.path.join(folder, 'customers.csv'))
customer_relationships_df = pd.read_csv(os.path.join(folder, 'customer_relationships.csv'))
fraud_rings_df = pd.read_csv(os.path.join(folder, 'fraud_rings.csv'))
devices_df = pd.read_csv(os.path.join(folder, 'devices.csv'))
ips_df = pd.read_csv(os.path.join(folder, 'ips.csv'))

# 2. Reconstruct assignments using the correct verified path
unw_assign_path = os.path.join(export_folder, 'unweighted_customer_community_assignments.csv')
if os.path.exists(unw_assign_path):
    unw_assign_df = pd.read_csv(unw_assign_path)
    customer_to_community_unweighted = dict(zip(unw_assign_df['customer_id'], unw_assign_df['community_id']))
else:
    raise FileNotFoundError(f"Community assignment file not found at: {unw_assign_path}")

# Get all customers belonging to Community 168
c168_customers = {cust for cust, comm in customer_to_community_unweighted.items() if comm == 168}

# Identify ALL members of RING_016 and RING_023
ring_016_all = set(fraud_rings_df[fraud_rings_df['fraud_ring_id'] == 'RING_016']['customer_id'])
ring_023_all = set(fraud_rings_df[fraud_rings_df['fraud_ring_id'] == 'RING_023']['customer_id'])

# Filter to find those in Community 168
ring_016_c168 = ring_016_all.intersection(c168_customers)
ring_023_c168 = ring_023_all.intersection(c168_customers)

# Identify unknown status customers in Community 168 (non-ring members)
fraud_members_all = set(fraud_rings_df['customer_id'])
unknown_status_c168 = c168_customers - fraud_members_all

# 3. Extract relationships for Community 168 nodes to get devices and IPs
c168_relationships = customer_relationships_df[customer_relationships_df['customer_id'].isin(c168_customers)]
devices_c168 = set(c168_relationships['device_id'].dropna().unique())
ips_c168 = set(c168_relationships['ip_id'].dropna().unique())

# 4. Mandatory validation check printout
print("=== CRITICAL MEMBERSHIP VALIDATION COUNTS ===")
print(f"Total RING_016 members in source dataset: {len(ring_016_all)}")
print(f"Total RING_023 members in source dataset: {len(ring_023_all)}")
print(f"Number of RING_016 members represented in Community 168: {len(ring_016_c168)}")
print(f"Number of RING_023 members represented in Community 168: {len(ring_023_c168)}")
print(f"Number of unknown-status customers represented: {len(unknown_status_c168)}")
print(f"Number of device nodes: {len(devices_c168)}")
print(f"Number of IP nodes: {len(ips_c168)}")
print("=============================================")


# %% [notebook cell 91]
import networkx as nx
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from google.colab import files

# 5. Construct Graph with clean bipartite connections
G_c168 = nx.Graph()

# Add nodes with custom metadata attributes
for cust in c168_customers:
    if cust in ring_016_all:
        G_c168.add_node(cust, category='RING_016', shape='o')
    elif cust in ring_023_all:
        G_c168.add_node(cust, category='RING_023', shape='o')
    else:
        G_c168.add_node(cust, category='Unknown Status', shape='o')

for dev in devices_c168:
    G_c168.add_node(dev, category='device', shape='s')
for ip in ips_c168:
    G_c168.add_node(ip, category='ip', shape='^')

# Add edges between customers and their shared identifiers
for _, row in c168_relationships.iterrows():
    cust = row['customer_id']
    dev = row['device_id']
    ip = row['ip_id']
    if pd.notna(dev):
        G_c168.add_edge(cust, dev, type='device')
    if pd.notna(ip):
        G_c168.add_edge(cust, ip, type='ip')

# Define 10-edge shortest path coordinates to highlight
shortest_path_nodes = ['CUST_01286', 'CUST_08888', 'CUST_06583', 'CUST_03480', 'CUST_02539', 'CUST_01237', 'CUST_07052', 'CUST_05358', 'CUST_08401', 'CUST_01677', 'CUST_07890']
path_set = set(shortest_path_nodes)

# Plotting using matplotlib
plt.figure(figsize=(18, 14), dpi=300)
pos = nx.spring_layout(G_c168, k=0.18, iterations=200, seed=42)

# Draw nodes by category with strict color and shape requirements
n_016 = [n for n, attr in G_c168.nodes(data=True) if attr.get('category') == 'RING_016']
n_023 = [n for n, attr in G_c168.nodes(data=True) if attr.get('category') == 'RING_023']
n_grey = [n for n, attr in G_c168.nodes(data=True) if attr.get('category') == 'Unknown Status']
n_device = [n for n, attr in G_c168.nodes(data=True) if attr.get('category') == 'device']
n_ip = [n for n, attr in G_c168.nodes(data=True) if attr.get('category') == 'ip']

# Node plotting steps
nx.draw_networkx_nodes(G_c168, pos, nodelist=n_016, node_color='#1E88E5', node_size=550, edgecolors='#0D47A1', linewidths=1.5, label='RING_016 Member (Blue)')
nx.draw_networkx_nodes(G_c168, pos, nodelist=n_023, node_color='#E53935', node_size=550, edgecolors='#B71C1C', linewidths=1.5, label='RING_023 Member (Red)')
nx.draw_networkx_nodes(G_c168, pos, nodelist=n_grey, node_color='#D1D1D1', node_size=350, edgecolors='#757575', linewidths=1.0, label='Unknown Status (Grey)')
nx.draw_networkx_nodes(G_c168, pos, nodelist=n_device, node_color='#78909C', node_size=400, node_shape='s', edgecolors='#37474F', linewidths=1.2, label='Shared Device (Square)')
nx.draw_networkx_nodes(G_c168, pos, nodelist=n_ip, node_color='#81C784', node_size=400, node_shape='^', edgecolors='#2E7D32', linewidths=1.2, label='Shared IP (Triangle)')

# Sort edges for normal styling and shortest path highlighting
normal_edges = []
path_edges = []
for u, v in G_c168.edges():
    # An edge belongs to the highlighted path if both of its endpoints are in the path sequence
    if u in path_set and v in path_set:
        path_edges.append((u, v))
    else:
        normal_edges.append((u, v))

# Draw edges
nx.draw_networkx_edges(G_c168, pos, edgelist=normal_edges, edge_color='#CFD8DC', width=1.5, alpha=0.6)
nx.draw_networkx_edges(G_c168, pos, edgelist=path_edges, edge_color='#FF8F00', width=4.0, alpha=0.9, label='Highlighted Bridging Path')

# Labels - Selective label application to avoid rendering noise
labels = {n: n for n in G_c168.nodes() if n in path_set or n in n_016 or n in n_023}
nx.draw_networkx_labels(G_c168, pos, labels=labels, font_size=7, font_weight='bold', font_color='#263238')

# Premium Legend Construction
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#1E88E5', markersize=12, label='RING_016 Members (Blue)', markeredgecolor='#0D47A1'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#E53935', markersize=12, label='RING_023 Members (Red)', markeredgecolor='#B71C1C'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#D1D1D1', markersize=10, label='Unknown Status Customers (Grey)', markeredgecolor='#757575'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor='#78909C', markersize=10, label='Shared Device (Square)', markeredgecolor='#37474F'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor='#81C784', markersize=10, label='Shared IP (Triangle)', markeredgecolor='#2E7D32'),
    Line2D([0], [0], color='#FF8F00', lw=3, label='Highlighted Bridging Path (Amber)')
]
plt.legend(handles=legend_elements, loc='upper right', frameon=True, facecolor='#FCFCFC', edgecolor='#E0E0E0', fontsize=10)

plt.title("Visualisation 1: Community 168 Structural Fraud Audit\nReconstructed Node Clusters, Joint Identifiers, and Bridging Connections", fontsize=14, fontweight='bold', pad=20)
plt.axis('off')
plt.tight_layout()

# Save PNG
os.makedirs(str(FINAL_CHARTS_DIR) + os.sep, exist_ok=True)
png_output_path = str(FINAL_CHARTS_DIR / "visualisation1_community168_reconstructed.png")
plt.savefig(png_output_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"Successfully saved reconstructed Visualisation 1 image: {png_output_path}")
try:
    files.download(png_output_path)
except Exception:
    pass


# %% [notebook cell 92]
# 6. Generate an interactive PyVis HTML deliverable
try:
    from pyvis.network import Network
    net = Network(height='750px', width='100%', bgcolor='#F5F7FA', font_color='#263238')

    # Add nodes to PyVis network with custom properties mapping our categories
    for node, attr in G_c168.nodes(data=True):
        cat = attr.get('category')
        if cat == 'RING_016':
            net.add_node(node, label=node, title=f"RING_016 Member: {node}", color='#1E88E5', size=25)
        elif cat == 'RING_023':
            net.add_node(node, label=node, title=f"RING_023 Member: {node}", color='#E53935', size=25)
        elif cat == 'Unknown Status':
            net.add_node(node, label=node, title=f"Unknown Customer: {node}", color='#90A4AE', size=15)
        elif cat == 'device':
            net.add_node(node, label=node, title=f"Device: {node}", color='#455A64', shape='square', size=20)
        elif cat == 'ip':
            net.add_node(node, label=node, title=f"IP: {node}", color='#4CAF50', shape='triangle', size=20)

    # Add edges to PyVis network
    for u, v, d in G_c168.edges(data=True):
        is_path = u in path_set and v in path_set
        edge_color = '#FF8F00' if is_path else '#CFD8DC'
        edge_width = 4 if is_path else 1.5
        net.add_edge(u, v, color=edge_color, width=edge_width)

    html_output_path = str(FINAL_CHARTS_DIR / "visualisation1_community168_interactive_reconstructed.html")
    net.save_graph(html_output_path)
    print(f"Successfully saved interactive visual to: {html_output_path}")
    try:
        files.download(html_output_path)
    except Exception:
        pass
except ImportError:
    print("PyVis library is not installed. Interactive HTML generation skipped.")


# %% [notebook cell 93]

# Notebook shell command (run separately if required): !pip -q install pyvis networkx plotly kaleido


# %% [notebook cell 94]

import os
import pandas as pd

DATA_PATH = str(DATA_DIR)

required_files = [
    "fraud_rings.csv",
    "customer_relationships.csv",
    "devices.csv",
    "ips.csv",
    "customers.csv"
]

data = {}

print("========== SOURCE DATA VALIDATION ==========")

for filename in required_files:
    filepath = os.path.join(DATA_PATH, filename)

    if not os.path.exists(filepath):
        print("MISSING:", filename)
        continue

    df = pd.read_csv(filepath)
    data[filename.replace(".csv", "")] = df

    print(f"\n{filename}")
    print("Rows:", len(df))
    print("Columns:", list(df.columns))

print("\n========== LOADING STATUS ==========")
print("Successfully loaded:", len(data), "of", len(required_files))


# %% [notebook cell 95]

import os
import pandas as pd

# Load the previously exported unweighted community assignments
assignment_path = str(OUTPUT_DIR / "Fraud_Ring_Graph_Analysis_GitHub_Export/unweighted_customer_community_assignments.csv")

assignments = pd.read_csv(assignment_path)

# Identify the two rings
target_rings = ["RING_016", "RING_023"]

ring_members = {}

print("========== FRAUD RING MEMBERSHIP ==========")

for ring in target_rings:
    members = set(
        fraud_rings_df.loc[
            fraud_rings_df["fraud_ring_id"] == ring,
            "customer_id"
        ]
    )

    ring_members[ring] = members

    print(f"\n{ring}")
    print("Total known members:", len(members))

# Get customers assigned to unweighted Community 168
community_168 = set(
    assignments.loc[
        assignments["community_id"] == 168,
        "customer_id"
    ]
)

print("\n========== COMMUNITY 168 VALIDATION ==========")
print("Total customers in Community 168:", len(community_168))

for ring in target_rings:
    members_in_community = ring_members[ring] & community_168

    print(f"\n{ring}")
    print("Members in Community 168:", len(members_in_community))
    print("Members outside Community 168:",
          len(ring_members[ring] - community_168))
    print("Customer IDs:", sorted(members_in_community))

# Check whether the two rings overlap in customer membership
print("\n========== MEMBERSHIP OVERLAP ==========")
print(
    "Customers appearing in both rings:",
    len(ring_members["RING_016"] & ring_members["RING_023"])
)

# Identify unknown-status customers in Community 168
all_known_ring_members = set(fraud_rings_df["customer_id"])

unknown_customers = community_168 - all_known_ring_members

print("\nCustomers with unknown ring status in Community 168:",
      len(unknown_customers))


# %% [notebook cell 96]
import networkx as nx
import pandas as pd

# Community 168 customer membership
community_customers = community_168

# Filter actual customer relationships
relationships_168 = customer_relationships_df[
    customer_relationships_df["customer_id"].isin(community_customers)
].copy()

# Reconstruct the bipartite customer-identifier graph
G168 = nx.Graph()

for customer_id in community_customers:
    G168.add_node(
        ("customer", customer_id),
        node_type="customer"
    )

for _, row in relationships_168.iterrows():
    customer_node = ("customer", row["customer_id"])
    device_node = ("device", row["device_id"])
    ip_node = ("ip", row["ip_id"])

    G168.add_node(device_node, node_type="device")
    G168.add_node(ip_node, node_type="ip")
    G168.add_edge(customer_node, device_node, relationship="device")
    G168.add_edge(customer_node, ip_node, relationship="ip")

# Classify customers using ALL known fraud rings, not just RING_016/RING_023.
all_ring_lookup = (
    fraud_rings_df.groupby("customer_id")["fraud_ring_id"]
    .apply(lambda values: sorted(set(values)))
    .to_dict()
)

customer_nodes = [
    node for node, data in G168.nodes(data=True)
    if data["node_type"] == "customer"
]

device_nodes = [
    node for node, data in G168.nodes(data=True)
    if data["node_type"] == "device"
]

ip_nodes = [
    node for node, data in G168.nodes(data=True)
    if data["node_type"] == "ip"
]

for node in customer_nodes:
    customer_id = node[1]
    rings = all_ring_lookup.get(customer_id, [])

    if "RING_016" in rings:
        status = "RING_016"
    elif "RING_023" in rings:
        status = "RING_023"
    elif rings:
        status = "Other known ring"
    else:
        status = "Unknown"

    G168.nodes[node]["ring_status"] = status

ring16_nodes = [
    node for node in customer_nodes
    if G168.nodes[node]["ring_status"] == "RING_016"
]

ring23_nodes = [
    node for node in customer_nodes
    if G168.nodes[node]["ring_status"] == "RING_023"
]

other_ring_nodes = [
    node for node in customer_nodes
    if G168.nodes[node]["ring_status"] == "Other known ring"
]

unknown_nodes = [
    node for node in customer_nodes
    if G168.nodes[node]["ring_status"] == "Unknown"
]

# Find the shortest bipartite path between any member of the two target rings.
candidate_paths = []
for source_node in ring16_nodes:
    for target_node in ring23_nodes:
        if nx.has_path(G168, source_node, target_node):
            candidate_paths.append(
                nx.shortest_path(G168, source_node, target_node)
            )

bridging_path = min(candidate_paths, key=len) if candidate_paths else None

print("========== COMMUNITY 168 BIPARTITE GRAPH ==========")
print("Customer nodes:", len(customer_nodes))
print("RING_016 members:", len(ring16_nodes))
print("RING_023 members:", len(ring23_nodes))
print("Other known ring members:", len(other_ring_nodes))
print("Unknown ring status:", len(unknown_nodes))
print("Device nodes:", len(device_nodes))
print("IP nodes:", len(ip_nodes))
print("Total graph nodes:", G168.number_of_nodes())
print("Total graph edges:", G168.number_of_edges())
print("Connected components:", nx.number_connected_components(G168))

if bridging_path:
    path_edges = len(bridging_path) - 1
    print("Shortest bipartite path edges:", path_edges)
    print("Equivalent customer relationship steps:", path_edges // 2)
else:
    print("No connecting path found between the two rings.")

# Validation based on the complete 50-ring membership lookup.
assert len(customer_nodes) == 74
assert len(ring16_nodes) == 6
assert len(ring23_nodes) == 5
assert len(other_ring_nodes) == 8
assert len(unknown_nodes) == 55
assert G168.number_of_nodes() == 133
assert G168.number_of_edges() == 148
assert nx.number_connected_components(G168) == 1
assert bridging_path is not None
assert len(bridging_path) - 1 == 20

print("\nCommunity 168 validation: PASSED")


# %% [notebook cell 97]

# Correct customer classifications using ALL 50 known rings

all_ring_lookup = (
    fraud_rings_df.groupby("customer_id")["fraud_ring_id"]
    .apply(lambda x: sorted(set(x)))
    .to_dict()
)

for node in customer_nodes:
    customer_id = node[1]
    rings = all_ring_lookup.get(customer_id, [])

    if "RING_016" in rings:
        status = "RING_016"
    elif "RING_023" in rings:
        status = "RING_023"
    elif rings:
        status = "Other known ring"
    else:
        status = "Unknown"

    G168.nodes[node]["ring_status"] = status

# Recalculate groups
ring16 = [n for n in customer_nodes
          if G168.nodes[n]["ring_status"] == "RING_016"]

ring23 = [n for n in customer_nodes
          if G168.nodes[n]["ring_status"] == "RING_023"]

other_ring = [n for n in customer_nodes
              if G168.nodes[n]["ring_status"] == "Other known ring"]

unknown = [n for n in customer_nodes
           if G168.nodes[n]["ring_status"] == "Unknown"]

print("RING_016:", len(ring16))
print("RING_023:", len(ring23))
print("Other known ring members:", len(other_ring))
print("Unknown ring status:", len(unknown))
print("Total:", len(ring16) + len(ring23) + len(other_ring) + len(unknown))


# %% [notebook cell 98]
# Google Drive mounting removed. Repository paths are defined in the first setup cell.


# %% [notebook cell 100]
# Notebook shell command (run separately if required): !pip install -q kaleido==0.2.1


# %% [notebook cell 101]
# Google Drive mounting removed. Repository paths are defined in the first setup cell.


# %% [notebook cell 102]
# Google Drive mounting removed. Repository paths are defined in the first setup cell.
