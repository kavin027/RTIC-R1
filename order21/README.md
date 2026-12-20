# Exploratory order control

From the repository root run `python -B order21/run.py`. The script reconstructs the 48 catalog/selector and pooled summaries from joint counts and compares the unchanged readouts with the archived nested controls. It checks the archived invariance diagnostics. No labels were used to choose the ordering.

For score-level verification, run `python -B order21/run.py --inputs INPUT_DIRECTORY` with authorized NPZs listed in `revision/public/inputs.csv`. Optional `--output NEW_DIRECTORY` writes the three aggregate CSVs. The script checks all input hashes, reproduces the original supports using `fw21/score.py` and evaluates both orders with the coordinate kernel. It swaps the second and third entries of complete triples only. Missing vertices are never added. For each request and class, H takes the minimum of E and S before the winning label is chosen. Hswap applies the same operation with the reversed S score.

* `patterns.csv` contains the joint correctness counts, including whether the sequential winner changed.
* `invariance.csv` reports request–class counts and maximum changes to E and T. changed_S_score counts changes exceeding 1e−10.
* `summary.csv` reports correct predictions. Fixes and losses use original S as reference. The Six rows pool queries across the six earlier catalogs, with MICCS separate. Budgets share requests and must be read separately.
