# Corrected search over closed triangles

The historical exhaustive search in the manuscript supplement considered every index triple but rejected the plane solution whenever the Gram determinant was at most 1e−14. A small, well-shaped triangle can have a tiny determinant. Keeping only its edges can change the winner. Use [search.py](search.py) for new searches. The historical files remain available for reproducing earlier numbers.

## Using the reference

From the code root run the following checks with assertions enabled.

    python -B search20/replay.py
    python -B search20/test_search.py

The first command verifies aggregate counts using the standard library. The second requires NumPy and Numba. It reproduces the failure on a unit-sphere triangle of radius 1e−4 and a competing repeated point. The former rule preferred the point at squared distance 9.00e−10 over the edges at 2.50e−9. The corrected score for the triangle is 2.50e−17. Another case requires the best face to exclude the nearest anchor. Tests also compare 105 synthetic cells to coordinate least squares and check ties.

For ordered binary64 unit registration vectors `x`, queries `q` and integer class boundaries `cuts` including both endpoints, run

```python
from search20.search import evaluate

scores = evaluate(x, q, cuts)
anchored, unrestricted = scores.argmin(axis=1).T
```

The last axis is A followed by Exact. A requires the nearest anchor among the three indices. Exact considers all triples. Both allow zero weights. The scorer uses the [coordinate-aware kernel](../cross/public/readouts.py) for every triple in increasing registration order. It includes all edges and uses reorthogonalized displacements on fragile triangles. With one or two registrations it uses the available point or segment. The first registered index breaks anchor ties and class order resolves equal winning scores. Search is cubic in the class size. The name Exact describes the support search. Projection uses floating-point arithmetic.

## What was recomputed

We checked all 14 frozen catalog and budget panels. The 28,442 decisions represent 14,221 requests under two budgets. The original scores and the corrected scores gave the same 28,442 winners for each of the four methods.

| Check | Coverage | Result |
|---|---:|---|
| Registration geometry | 82,016,443 class-specific triples | 1,017 historical skips, all with equal-coordinate registrations |
| Literal A and Exact search | 500,879 request–class cells | Maximum absolute score difference 0 for each method |
| A and Exact with unchanged formulas | 456,599 additional cells | Archived minima reused |
| MTR-CES (R1) and fixed-pair C | All 957,478 cells | Maximum absolute score difference 0 for each method |
| A in [anchor19](../anchor19/README.md) compared with registration-order A | All 957,478 cells | Maximum absolute difference 1.080e−14, no winner changes |

The 1,017 skipped triples comprise 682 in BANKING77 Full and 335 in HWU64 Full. All triggered the coordinate guard. The counts with queries included are 31,824 for A and 2,461,020 for Exact. A is a subset of Exact. The literal rerun covered every request in all nine affected classes (21,708 cells), every Cap-10 cell, and the first and last queries of every remaining Full class. It evaluated 6,288,397,392 closed triangles. The original search covered 186,545,841,437 query–triple combinations.

### Why the remaining scores were reusable

Write `u, v, w` for the three squared side lengths in index order. Set `d = uv − ((u+v−w)/2)²` and `r = d/(u+v)²`. The audit flags a class if any registration pair repeats coordinates, a squared side is at most 1e−12, a determinant is at most 1e−12, or a relative determinant is at most 1e−4. This includes the historical cutoff, all coordinate guards and the alternate quadratic evaluation for thin triangles. These tests depend on registrations alone. Distinct-coordinate triples had minimum `d` of 4.456e−6 and minimum `r` of 2.318e−4. The smallest nonduplicate squared side was 7.195e−4.

For unflagged classes the same edges and admissible plane solutions use the same arithmetic in both versions. The historical scan minimizes edges once, then tests interiors. Each edge belongs to a triangle containing the anchor, so the new literal scan can minimize those same edges within triangles. Both use the same registration order for the plane calculation. The audit reuses archived A and Exact minima outside the literal checks. It also selects every request with a historical A or Exact top-two class gap at most 1e−10 for literal rechecking. No such requests occurred. The minimum corrected gaps were 6.207e−6 and 6.364e−6 for A and Exact respectively. This comparison addresses the changed numerical branches on the frozen data. It provides no universal roundoff bound.

The anchor19 implementation puts the anchor first in the plane calculation. This changes 336,346 floating-point values at very small scales. The two A implementations agree within 1.080e−14 in every cell. Among 28,320 certified decisions, all agree with C and 366 differ from Exact. The certificate covers C. Overall 372 R1 decisions differ from Exact.

## Repeating the numerical audit

Use an authorized set of inputs and the retained historical four-method score files. The run used Python 3.13.14, NumPy 2.2.1, Numba 0.65.0, six Numba threads and one BLAS thread. See [dependencies](../four/requirements.txt). Reduction order can affect the last bits.

    python -B search20/audit.py --inputs INPUTS --archive LEGACY --out NEW_PRIVATE

The input and archive directories contain matching TASK-BUDGET.npz files. The script checks each ordered `x, q, cuts, gold` array against the [input manifest](../revision/public/inputs.csv). LEGACY holds `score` in R1, C, A, Exact order, plus `methods, pred, gold, cuts, candidates`. [panels.csv](panels.csv) records SHA-256 of the C-order binary64 score array in each archive. The command checks these hashes and archived argmins. It writes only to a new private directory. With `--full` it also enumerates all remaining Full cells. That option changes the coverage relative to the published audit. The direct `evaluate` interface needs no score archive.

* [panels.csv](panels.csv) counts each registration triple once per panel, then gives query-weighted guard and evaluation counts. The distinct-coordinate counts track the historical cutoff, the coordinate guard, the relative threshold and the absolute 1e−12 threshold.
* [scores.csv](scores.csv) reports tested cells, nonzero differences, differences above 1e−10, maxima and class winner checks. Near ties include exact ties. A19 uses registration-order A as its baseline.
* [decisions.csv](decisions.csv) gives corrected totals and joins scan decisions and fourth-point comparisons from the supplement. H4 fixes and losses are relative to Exact. Capped MICCS has 222 fixes and 104 losses.

The offline supplement includes anonymous comparisons and a separate `search20/replay.py` for reconstructing these tables. Repeating the original projections requires the authorized vectors. The MICCS terms in the [project README](../README.md) apply.
