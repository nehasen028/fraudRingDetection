# Unsupervised Graph Analysis for Fraud-Ring Detection

## 1. Overview

This folder contains the unsupervised graph-analysis component of the
fraud-ring detection capstone project. The objective is to identify
customer communities from shared device and IP relationships, then
compare unweighted and weighted graph approaches.

The analysis is exploratory: a detected community or shared identifier
indicates a relationship in the available data, not proof that customers
coordinated or committed fraud.

## 2. Objectives

-   Represent customer relationships through shared devices and IP
    addresses.
-   Detect customer communities using Louvain community detection.
-   Compare an unweighted graph with an inverse-frequency weighted
    graph.
-   Evaluate whether known synthetic fraud-ring members are recovered
    within detected communities.
-   Assess the consistency of community assignments across repeated runs
    using the Adjusted Rand Index (ARI).
-   Examine connections between known fraud rings that occur in the same
    detected communities.

## 3. Data used

The notebook uses the project datasets stored in Google Drive:

  -----------------------------------------------------------------------
  Dataset                             Role in this analysis
  ----------------------------------- -----------------------------------
  `customer_relationships.csv`        Maps customers to device and IP
                                      identifiers; provides the
                                      relationship data used to construct
                                      the graph.

  `devices.csv`                       Device reference information.

  `ips.csv`                           IP reference information.

  `customers.csv`                     Customer reference information.

  `fraud_rings.csv`                   Known synthetic fraud-ring
                                      membership, used for post-detection
                                      evaluation rather than graph
                                      construction or clustering.
  -----------------------------------------------------------------------

The graph topology is based on customer, device and IP relationships.
Known fraud-ring labels are kept out of graph construction and community
detection and are used after clustering to evaluate recovery.

## 4. Methodology

### 4.1 Graph construction

Customers are represented as nodes. Customers are connected when they
share a device identifier or an IP identifier. The resulting customer
relationship graph is analysed in two forms:

-   **Unweighted graph:** an edge represents a shared identifier
    relationship without adjusting for how widely the identifier is
    shared.
-   **Weighted graph:** shared-identifier contributions are reduced
    according to identifier frequency.

### 4.2 Inverse-frequency weighting

For an identifier shared by (N) distinct customers, the contribution
used in the weighted graph is:

\[ w = `\frac{1}{N-1}`{=tex} \]

This gives a larger contribution to a relationship based on a less
widely shared identifier and a smaller contribution to an identifier
shared by many customers. The weighting is a measure of relationship
specificity within this dataset; it does not establish that a
relationship is suspicious.

### 4.3 Community detection

Louvain community detection is applied separately to the unweighted and
weighted graphs. The resulting customer-to-community assignments are
exported for downstream analysis and comparison.

### 4.4 Evaluation and stability

Known synthetic fraud-ring membership is used after community detection
to evaluate whether members of each known ring are recovered within
detected communities. The notebook also repeats community detection
across multiple random seeds and compares the resulting partitions using
pairwise Adjusted Rand Index (ARI).

ARI measures similarity between two community partitions. It is not a
fraud-detection accuracy metric.

### 4.5 Mixed-ring connectivity

The analysis identifies pairs of known fraud rings that appear within
connected communities and records their shortest customer-to-customer
relationship paths. Direct shared-device/IP relationships are
distinguished from indirect paths where the source analysis supports
that distinction.

## 5. Key results

The validated exported outputs show:

  Measure                                   Unweighted   Weighted
  --------------------------------------- ------------ ----------
  Customers assigned                            10,000     10,000
  Detected communities                           1,432      1,420
  Largest community                                149        154
  Average community size                         6.983      7.042
  Modularity                                  0.972621   0.966170
  Known synthetic fraud rings recovered       50 of 50   50 of 50

The recovery result is specific to the 50 known synthetic rings in this
dataset. It should not be interpreted as 100% real-world fraud
detection.

### 5.1 Stability results

The pairwise ARI matrices contain ten runs for each graph approach. The
validated off-diagonal ARI ranges are:

  Graph approach     Off-diagonal ARI range
  ---------------- ------------------------
  Unweighted                   0.701--0.800
  Weighted                     0.582--0.688

The unweighted partitions are more similar to one another across these
runs than the weighted partitions in the exported matrices. ARI values
describe partition agreement, not model accuracy.

### 5.2 Community 168 example

The unweighted Community 168 network contains 74 customers:

-   6 members of `RING_016`
-   5 members of `RING_023`
-   8 members of other known fraud rings
-   55 customers whose ring status is unknown

The reconstructed bipartite representation contains 35 device nodes and
24 IP nodes, for 133 total nodes and 148 edges. The shortest path
between a member of `RING_016` and a member of `RING_023` is 20 edges in
the customer-identifier bipartite graph, equivalent to 10
customer-to-customer relationship steps.

Unknown ring status does not mean a customer is legitimate.

### 5.3 Mixed fraud-ring connections

The mixed-ring analysis contains seven known ring-pair comparisons: one
direct device connection and six indirect connections. The exported
shortest-path lengths range from 1 to 13 customer-to-customer
relationship steps. Refer to `mixed_fraud_ring_connection_analysis.csv`
for the pair-level results.

A direct device connection or an indirect path indicates graph
connectivity only. It does not prove coordination or criminal activity.

## 6. Visualisations

The `visualizations/` subfolder contains PNG images for reports and
self-contained HTML files for interactive exploration:

  -------------------------------------------------------------------------------
  File                                        Description
  ------------------------------------------- -----------------------------------
  `01_community_168_fraud_ring_network.png` / Customer-identifier network for
  `.html`                                     unweighted Community 168, with
                                              known ring membership groups and
                                              the shortest connecting path
                                              highlighted.

  `02_community_size_distribution.png` /      Comparison of community-size
  `.html`                                     distributions for weighted and
                                              unweighted Louvain.

  `03a_unweighted_seed_stability_ari.png`     Pairwise ARI heatmap for unweighted
                                              runs.

  `03b_weighted_seed_stability_ari.png`       Pairwise ARI heatmap for weighted
                                              runs.

  `03_seed_stability_ari_heatmaps.html`       Interactive comparison of both ARI
                                              matrices.

  `04_mixed_fraud_ring_connections.png` /     Ring-to-ring graph of the seven
  `.html`                                     mixed-ring comparisons, with direct
                                              and indirect connections
                                              distinguished.
  -------------------------------------------------------------------------------

## 7. Key output files

  -------------------------------------------------------------------------------------
  File                                              Contents
  ------------------------------------------------- -----------------------------------
  `community_level_summary.csv`                     Community-level summary statistics
                                                    for the two graph approaches.

  `fraud_ring_recovery_evaluation.csv`              Recovery evaluation for the 50
                                                    known synthetic fraud rings.

  `mixed_fraud_ring_connection_analysis.csv`        Seven mixed-ring pair comparisons
                                                    and their connection/path
                                                    information.

  `unweighted_customer_community_assignments.csv`   Customer-to-community mapping for
                                                    the unweighted graph.

  `weighted_customer_community_assignments.csv`     Customer-to-community mapping for
                                                    the weighted graph.

  `unweighted_ari_matrix.csv`                       Pairwise ARI values across
                                                    unweighted runs.

  `weighted_ari_matrix.csv`                         Pairwise ARI values across weighted
                                                    runs.
  -------------------------------------------------------------------------------------

## 8. How to run

1.  Open `01_Unsupervised_Graph_Analysis.ipynb` in Google Colab.
2.  Ensure the project datasets are available in the Google Drive folder
    expected by the notebook: `Fraud_Ring_Revised_Dataset`.
3.  Mount Google Drive when prompted.
4.  Run the notebook cells in order.
5.  Check the generated output paths before exporting or replacing
    repository files.

The notebook uses Python data-analysis and graph libraries, including
pandas, NumPy and NetworkX, along with plotting libraries for
visualisation. Use the import/install cells in the notebook as the
source of truth for the exact environment requirements.

## 9. Limitations and interpretation

-   The dataset contains synthetic known fraud-ring labels; results do
    not establish performance on live banking data.
-   Known ring labels are used for post-detection evaluation, not for
    constructing the graph or running Louvain.
-   Shared devices and IP addresses can arise from legitimate shared
    access, households, workplaces, public networks or other benign
    circumstances.
-   Customers with unknown ring status must not be labelled legitimate
    or fraudulent based only on this analysis.
-   A connected path between two known rings does not prove
    coordination.
-   The analysis does not contain transaction timestamps suitable for
    establishing a chronological early-warning capability.
-   The reported 100% recovery applies only to the 50 known synthetic
    rings represented in this dataset.
-   Community detection results depend on graph construction, identifier
    coverage, weighting choices and algorithm settings.

## 10. Reproducibility and project files

This folder contains the notebook, selected analytical CSV outputs and
visualisations. The original source datasets are maintained separately
in the project's data location and are not duplicated here.

For questions about the wider project, refer to the repository's root
README and project documentation.
