# Selection and fitting in multi-triangle intent classification

Each request faces the same intents under nine classifiers. Each selector supplies one ordered support per request and intent. All three readouts reuse that support. This comparison is retrospective, including the Frank–Wolfe comparisons on MICCS. Only the earlier nearest-versus-CES contrast has the status described in the original MICCS plan.

## Run without corpora

From the repository root, using Python 3.13, run

```sh
python -m pip install -r fw21/requirements.txt
python -B fw21/replay.py
python -B fw21/ledger.py
python -B fw21/test_paths.py
```

The first two scripts use only NumPy and pandas. The first is the grouped replay. It reconstructs the pooled and individual results from joint correctness counts by reference class. The ledger script reconstructs the signed interaction contributions. The last script uses Numba and checks support selection against a direct coordinate implementation on synthetic unit vectors. It includes zero steps, repeated points and classes with fewer than three examples.

## How to read the grid

| First letter | Selection of the support |
|---|---|
| N | Three nearest records in increasing squared distance |
| F | The actual two Frank–Wolfe trials after the nearest record. Maximize the residual inner product before the line search. Repeated indices remain in the trial log. A zero step contributes no new vertex |
| R | Complementary example selection (CES). Compare the residual **after** each candidate line search, first from the nearest record and then from the fitted segment |

| Second letter | Squared-distance readout |
|---|---|
| E | Closest point on any of the three closed edges |
| S | Sequential fit along the first segment and then toward the third vertex |
| T | Joint fit over the closed triangle, including its edges |

FS is the original three-point Frank–Wolfe control. FT refits its selected vertices jointly. RT is MTR-CES. E and S need not improve on one another. Both are feasible under T, so a lower distance alone cannot establish better classification. H in the additional nested check is the smaller of E and S **per class** before prediction.

## Correct decisions by budget

| Panel | Queries | NE | NS | NT | FE | FS | FT | RE | RS | RT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Six, full | 5,421 | 4,868 | 4,863 | 4,870 | 4,910 | 4,932 | 4,933 | 4,922 | 4,942 | 4,940 |
| Six, Cap-10 | 5,421 | 4,587 | 4,604 | 4,604 | 4,612 | 4,657 | 4,655 | 4,614 | 4,659 | 4,659 |
| MICCS, full | 8,800 | 6,525 | 6,566 | 6,557 | 6,636 | 6,808 | 6,798 | 6,700 | 6,880 | 6,884 |
| MICCS, Cap-10 | 8,800 | 4,211 | 4,379 | 4,373 | 4,229 | 4,492 | 4,497 | 4,266 | 4,540 | 4,552 |

Six pools BANKING77, Curekart, HWU64, QIC, SNIPS and SOFMattress. Macro recall averages per-intent recalls within each catalog and then weights the six catalogs equally. Full and Cap-10 reuse the queries. Do not aggregate across budgets.

RT gains 86 and 55 decisions over FT on MICCS. The additional benefit of going from E to T under R rather than F is smaller, at 22 and 18 signed units. Both interaction intervals include zero. The first comparison asks which classifier is more accurate. The second asks how much of their difference appears only after admitting the interior.

## Files and verification boundary

* `patterns.csv` groups the nine binary correctness indicators and their multiplicity by catalog, budget and reference stratum. Its entries are counts. There are no request rows, user text or embeddings in this directory.
* `replay.py` reconstructs `cells.csv`, `intents.csv`, `effects.csv`, `protect.csv`, `strata.csv` and the correctness contrasts in `pairs.csv`. Each row in pairs compares the method in `to` against the method in `ref`. The two fields same and wrong_switch require row-local prediction identities in the offline supplement. Direct effects compare R with N or F at one readout. I is the T difference minus the E difference. I_seq and I_refit split I at S. One request may contribute two signed units.
* `protect.csv` conditions on both compared E decisions being correct, or on all three being correct. Positive saved means fewer losses for R. The paired percentile intervals use 10,000 common draws stratified by catalog and reference intent, seed 20261221. Conditional denominators vary in the same draws. These fixed-registry intervals have no multiple-comparison adjustment.
* `rivals.csv`, `quartiles.csv` and `margin_check.csv` summarize the strongest competing class, the lowest pre-fill margin among jointly correct decisions and the post-hoc initial-margin sensitivity check. The offline supplement verifies these from anonymous margins. `nested.csv` gives H and its neighboring readouts.
* `geometry.csv` describes request–class comparisons. The flat condition tests whether any remaining vertex improves on the selected edge through its second endpoint. The first-endpoint search already optimized over all its partners. The gain identities are checked on nondegenerate candidates with positive residual alignment above 1e-10. Strict splits require a common prefix, positive moves and preferences separated by more than 1e-10 in both rankings. Those tolerances are diagnostic only.
* `history.csv` and `reconcile.csv` record historical comparisons. `independent.csv` reports the second implementation of the scoring step on frozen vertices. These numerical audits cannot be reconstructed from correctness counts alone.

## Comparing intervals

The main paper retains the original paired intervals for RT versus NT and the corresponding interaction in Table 5. They are archived in original_intervals.csv. The recomputation in effects.csv uses a new common set of draws across all nine cells. The estimates coincide, but Monte Carlo endpoints can differ slightly. For example, the MICCS Cap-10 interaction is 124 units with an original interval of 0.80 to 2.01 points and a new interval of 0.80 to 2.02. Supplement S8 reports the new draws. The ledger checks the original point estimates, not the original sampling stream.

## Optional replay with authorized vectors

`score.py` takes ordered unit vectors and class offsets. The function `score(x,q,cuts,mic=False)` never receives labels. It returns all nine score arrays, winners, support indices, FW trials and step sizes, and geometry checks. Supports use local indices, with −1 for absent points. The paths use the original tie handling. The six-catalog F path uses two trials and per-class products. MICCS uses catalog-wide products and stops at a nonpositive step. These algebraically equivalent rankings can differ in finite precision.

For an authorized copy of the original arrays, run

```sh
python -B fw21/score.py INPUT_DIRECTORY revision/public/inputs.csv
```

Each file named `TASK-BUDGET.npz` must contain arrays `x`, `q`, `cuts`, `gold` in manifest order. Offsets begin at zero and end at the registration count. The command checks array digests, the nine correct counts, geometry totals, nested H counts and numerical agreement with `coordinate.py`. Hardware or BLAS differences can affect exact tie counts. This is an audit with additional exhaustive diagnostics, unsuitable for benchmarking the production path. The public release omits these vector files.

## Edge ties on MICCS Cap-10

This exploratory check changes only the priority among tied minimum edge scores. Each draw gives every registry record one priority, shared across all requests. We drew 100 independent permutations with NumPy default_rng seed 20261221, without examining the labels to set order. The reported range describes tie sensitivity on the same requests. Run the first command for the released count distribution, or the second to repeat the scan with authorized inputs.

    python -B fw21/ties.py
    python -B fw21/ties.py INPUT_DIRECTORY/MICCS-cap10.npz
