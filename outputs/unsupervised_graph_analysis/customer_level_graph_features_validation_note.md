# Validation note — corrected customer-level graph features

## Source files used
- `unweighted_customer_community_assignments(1).csv` uploaded in this conversation (10,000 rows; 10,000 unique customers; `graph_type` = `unweighted`).
- `customers.csv` from the `Fraud_Ring_Revised_Dataset.zip` archive in the Library.
- `customer_relationships.csv` from the same revised-dataset archive.

The customer master file in the archive matches the separately stored Library `customers.csv`.
The revised relationship file in the archive differs from the separately stored Library `customer_relationships.csv` for 120 device IDs and 120 IP IDs. The revised archive version was used because it includes the documented revised shared-access groups. The older separately stored relationship file was not used.

## Checks passed
- Output contains 10,000 rows and 19 columns.
- `customer_id` is unique; no duplicate customers.
- Exact customer ID coverage across the customer master, uploaded assignment file, and revised relationship file.
- All 10,000 assignments are `unweighted`; 1,432 distinct community IDs.
- Community sizes sum to 10,000.
- No missing values in the output.
- Community density values are within [0, 1].
- The uploaded assignment file's Community 168 contains 74 customers and 19 listed known-ring members: 6 from RING_016, 5 from RING_023, and 8 from RING_024. This matches the previously documented Community 168 composition.
- Revised relationship data contains 30 device/IP combinations shared by exactly four customers who are not listed in the known-ring file, consistent with the revised dataset change log.
- Reconstructed relationship graph has 10,000 customer nodes and 14,451 undirected edges. 260 edges (1.7992%) connect customers assigned to different communities. This is not a failed check: Louvain communities may have edges between them; the assignments are not required to be disconnected components.

## Feature definitions
- `community_id`: original uploaded community label; identifier only, not a predictor.
- `community_size`: number of assigned customers in that community.
- `community_internal_edge_count`: number of unique undirected customer-pair edges within that community.
- `community_density`: internal unique edges divided by all possible customer pairs in the community; singleton communities have density 0.
- `community_average_customer_degree` / `community_max_customer_degree`: average / maximum total customer degree in the full graph among community members (includes links to customers outside the community).
- `community_external_edge_count`: number of graph edges from members of that community to customers assigned to other communities. A cross-community edge is counted for each of its two communities.
- `customer_direct_connection_count`: number of distinct other customers directly connected by a shared device or IP.
- `customer_shared_identifier_connection_strength`: sum of shared device/IP identifiers across the customer's direct customer connections. If the same pair shares both a device and an IP, it contributes 2.
- `customer_inverse_frequency_weighted_degree`: sum of inverse-frequency contributions for the customer's device and IP identifiers; each shared identifier contributes 1/(number of distinct customers using it - 1). This describes relationship specificity, not fraud probability.
- `shared_device_other_customer_count` / `shared_ip_other_customer_count`: number of other customers using the customer's device / IP identifier.
- `shared_device_is_shared` / `shared_ip_is_shared`: 1 if the corresponding identifier is used by at least one other customer, otherwise 0.

## Important limitations
- Louvain was not rerun. The uploaded community assignments were preserved exactly.
- The customer graph was reconstructed from the revised relationship data using shared device and IP only. SIM is not used as an edge source, consistent with the documented graph methodology.
- The file contains graph/network features and customer master attributes only. It does not contain transaction behavioural features.
- The supplied known-ring file is not an independently verified exhaustive ground truth. Absence from it must not be interpreted as confirmed legitimate.
- Synthetic dataset results do not establish real-world bank fraud performance.
- The dataset has no transaction timestamps, so it cannot support chronological, velocity, burst, or real-time early-detection claims.
- `community_id` must be retained only for grouping/aggregation and excluded from supervised model predictors.
