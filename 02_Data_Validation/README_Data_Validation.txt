307-MEMBER V2.1 DATA VALIDATION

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

The split keeps each fraud ring within a single partition.
The validation summary records the checks performed and their outcomes.

Dataset version: V2_Revised_Dataset_V2_1