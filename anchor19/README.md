# How much gain survives the second choice?

This retrospective calculation uses the same frozen registrations and queries in both budgets. It covers 14 panels, 957,478 query–intent cells and 14,221 distinct requests. Full and Cap-10 reuse requests. Distinct classes of a request also share its query.

## Geometry

Fix the nearest registered example a of one intent. All four numbers below are **reductions in squared distance relative to a**, with larger values indicating better fits.

| Symbol | Search |
|---|---|
| G | Best closed segment from a. Its partner is b. |
| T | Closed triangle chosen by MTR-CES (T3). |
| C | Best closed triangle containing a and b, allowing any remaining registration. |
| A | Best closed triangle containing a, allowing any unordered pair of other registrations. |

The listed vertices may receive zero weight. A keeps the nearest anchor in the candidate set. The unrestricted three-point comparator in the paper also allows triples without it. The scan uses registry order for ties, lexicographic order for partner pairs and catalog order for a tied class score. The scorer treats records with equal coordinates as distinct indices and uses the same coordinate fallback for fragile triangles as [the public kernel](../cross/public/readouts.py). It computes C and A as independent minima over the same enumeration. No search score uses a label.

Let the two displacements from a to the winning partners for A have angle phi. The manuscript calls this factor beta. The script computes kappa = (1 + cos(phi))/2 directly from their coordinates. This is a retrospective factor for the second choice. The fixed-pair third-choice theorem in the paper uses a different angle. We test 0 <= kappa A <= G <= T <= C <= A. This comparison concerns fit gain. A larger gain for an individual class can help or hurt prediction.

The segment bound can be attained with unit vectors. Take 0 < k < 1, 0 < h < min(1, 2k), a = (1,0,0), partners (1−2k, ±2√(k(1−k)), 0) and query (1−h, 0, √(2h−h²)). The edge steps both equal h/2, so G = kh². The plane projection (1−h,0,0) gives each partner weight h/(4k), so A = h² and kappa = k. The synthetic test also perturbs the query to break the segment tie.

## Replaying the results

From the public code root with NumPy 2.2.1 installed, run

    python -B anchor19/replay.py

The public replay checks coverage, weighted band means, loss counts and totals, the loss decomposition, T3 counts against [the earlier scores](../four/scores.csv), decision changes and their intervals. It displays the recorded medians. To recompute all quantiles, numerical discrepancies and conditional means from anonymous cells, use the following command from the **manuscript supplement root**.

    python -B code/anchor19/replay.py --cells bounds19/anchor/cells.npz

The offline archive has one matrix per TASK-BUDGET in manifest order. Each row is (G, T, C, A, kappa). Rows are sorted lexicographically by these values, with no query or class key. Individual predictions cannot be recovered from this ordering. The file supports checks on the recorded gains. Repeating the geometric searches requires the original ordered vectors.

## Tables and denominators

* [summary.csv](summary.csv) reports each panel and a cell-weighted pool of the six benchmarks (Six). MICCS remains separate. All numerical inequalities use absolute tolerance 1e-10 on the squared-distance scale. The max_error field is the largest positive part across the chain, including nonnegativity of G. The max_bound_error field isolates kappa A − G. A missing direction uses the equality G = A. All measured cells have a defined angle.
* A positive cell has A > 1e-10. An active cell also has A − G > 1e-10, so a single segment cannot attain the optimum within tolerance. Angle, ratio and slack summaries use the 957,021 active cells. The labels ga, ta, ca mean G/A, T/A, C/A. Slack equals G/A − kappa. Quantiles use linear interpolation. Columns ending in positive_mean include every positive cell, even those already solved by a segment.
* Losses ca, ta, tc are A − C, A − T, C − T respectively. Each count and rate uses the number above tolerance and the entire panel as denominator. The conditional mean uses only losses above tolerance. Sums retain the unthresholded differences. The ca_share field is sum(A − C) / sum(A − T), the fraction of total loss relative to A attributable to fixing b after allowing the best third choice. Counts of positive losses can overlap.
* [bands.csv](bands.csv) separates zero (A at or below tolerance), edge (positive but inactive), and active cells by kappa. The thresholds 0.6, 0.7 and 0.8 are descriptive only. Each cut belongs to the higher group. Empty groups are omitted.
* [counts.csv](counts.csv) groups the three predicted labels by task, budget, reference intent and equality pattern. Zero is correct. A shared positive code means the same incorrect label within that pattern. The codes have no identity across patterns. [paired.csv](paired.csv) gives changes in predictions, including wrong-to-wrong switches, and accuracy differences in percentage points. The 95% percentile intervals use 2,000 paired resamples within task and reference intent, with a single NumPy generator seeded 20261219 in manifest order. The Six accuracy differences pool requests. The intervals condition on the observed registries and omit protocol selection. They do not compare budgets.

## Repeating the search

The synthetic tests and coordinate search require Numba. The tested environment uses Python 3.13 and the versions in [four/requirements.txt](../four/requirements.txt). The following commands run from the public code root.

    python -B anchor19/test_anchor.py -v
    python -B anchor19/geometry.py --inputs INPUTS --private PRIVATE
    python -B anchor19/aggregate.py --private PRIVATE --out NEW_TABLES --cells NEW_CELLS.npz

INPUTS must hold one TASK-BUDGET.npz per row in [the frozen manifest](../revision/public/inputs.csv). The arrays are class-grouped float64 unit registration vectors x, ordered float64 unit queries q, cumulative integer class boundaries cuts including both ends, and reference class indices gold. The runner checks each array digest. For custom arrays use geometry.evaluate(x, q, cuts) directly. It returns five squared residuals and the factor, in the order specified by geometry.COLUMNS. One- and two-example classes use the available hull for all fits and an undefined factor.

Choose an empty, private directory for PRIVATE and a new output path for NEW_TABLES. PRIVATE contains per-request residuals and labels and must stay local. Omit --cells to export aggregates alone. The measured run used six Numba threads and one BLAS thread. The script scores one class at a time and enumerates all pairs, with quadratic work in the number of registered examples per class.

The MICCS aggregates follow the attribution and data terms in the [project README](../README.md).
