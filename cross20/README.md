# Choosing and scoring a third example

This retrospective diagnostic keeps the first two CES choices and scans every remaining registry position. A two-letter code names the third-example selector first and the readout second. E takes the best of the three closed edges. S projects onto the segment joining the first fitted point to the new example. T projects onto the closed triangle. Thus SE, SS and ST are the earlier RE, RS and RT, and TT is fixed-pair completion C. The nearest-three comparison remains separate.

E, S and T choose the earliest exact minimizer in registry order. X chooses the last E minimizer to measure sensitivity to ties. The subsequent Y analysis was added after inspecting these four selectors. Y minimizes E, then S among E minimizers, then registry index. Its only new readout is YT because YE equals EE. X and Y leave the first pair and class tie rule unchanged. Y uses interior information to resolve E ties, so it tests whether S can serve as a secondary criterion.

## Offline replay

From the repository root, run the two commands below with NumPy 2.2.1. They verify all reported accuracy, paired-change and interaction tables against the anonymous stratum counts.

    python -B cross20/replay.py
    python -B cross20/followup.py

Both analyses use 10,000 multinomial bootstrap draws within each catalog and reference intent, pairing all methods and both budgets by request identifier. Draws use NumPy default_rng with seed 20261220, with a fresh stream for the follow-up. Each stream traverses sorted catalogs, integer strata and lexicographic joint correctness patterns in file column order. Bounds are pointwise 95% percentile intervals with linear interpolation. They condition on the observed registries and references. Some requests have different text versions across budgets. Dev6 pools requests from six development catalogs and excludes MICCS.

| File | Interpretation |
|---|---|
| counts.csv, tie_counts.csv | One means correct. The last column counts matching patterns for both budgets, first for E/S/T/X and then in the separate file for EE, SE, ST, YT. |
| accuracy.csv | Number correct and percent accuracy for the twelve original cells. |
| paired.csv | For A-B, fixes are correct only under A and losses correct only under B. Units equal fixes minus losses. |
| interaction.csv | For selectors A-B and readouts U-V, the contrast is (AU − AV) − (BU − BV). Units sum the signed request contributions. |
| selection.csv | Counts over eligible request-intent pairs. A tie has more than one minimizing index, flat means no strict gain over the first segment and small means gain at most 1e-12. Flat_tie is the intersection. Same denotes equal third indices. Guarded counts candidate evaluations using the coordinate fallback. Class_tie counts requests with tied winning intents. |
| inclusion.csv | S membership in the set of E minimizers, overall and separately under tied and unique E minima. |
| followup.csv | YT alone gives accuracy in percent. The remaining rows give paired changes and the interaction (ST − SE) − (YT − EE). |

All contrast estimates and their endpoints are in percentage points. A selector with a better geometric score can still change a correct label to a wrong one. Neither a small difference nor a confidence interval covering zero establishes equivalence.

## Repeat the geometric calculation

The synthetic tests and vector-based computations additionally use Numba 0.65.0. The tests include an independent coordinate solver, exact ties, duplicate points, short classes and a small triangle whose interior matters.

    python -B cross20/test_cross.py

With authorized archives, replace INPUTS and LOCAL below with an input directory and a fresh local output path. The archives are named TASK-BUDGET.npz with ordered unit-vector matrices x and q, intent offsets cuts and integer references gold. Array hashes must match [the panel manifest](../revision/public/inputs.csv). Use one BLAS thread for reproducibility. The scorer uses binary64 and the existing CES segment recursion. Guarded faces use coordinate projections. Exact tie counts can depend on floating-point arithmetic.

    python -B cross20/score.py --inputs INPUTS --out LOCAL/rows
    python -B cross20/tiebreak.py --inputs INPUTS --rows LOCAL/rows --out LOCAL/tie
    python -B cross20/replay.py --rows LOCAL/rows
    python -B cross20/followup.py --root LOCAL

The last two commands additionally verify selection diagnostics and counts from local rows. Optional `--history ARCHIVE` on score.py checks all four reused predictions and CES vertices against the original third-point archive. The supplementary replay independently checks the anonymous evidence. Neither raw text nor vectors are distributed here.
