# A fourth example in MTR-CES

The main classifier still selects one triangle per intent. This folder contains a retrospective analysis on the six benchmark catalogs and MICCS, each under Full and Cap-10. The prespecified MICCS test concerned the two selectors crossed with the edge and triangle readouts. It did not include a fourth example.

## Quick replay

From the repository root, install requirements.txt and run

    python -B four/replay.py

This command needs only NumPy. It prints the four rows of Table 20 and checks every panel. The manuscript supplement also supplies the per-request checks of timing, changes between two wrong predictions and the table source.

## What the comparisons measure

For each intent and request, T3 is the MTR-CES triangle. Write r3 for the projection onto T3. Among unused registered examples, select w by the minimum squared distance from the request to the segment [r3,w]. Break exact ties in registration order. If no fourth example exists, keep T3.

* B4 scores the best of the four closed triangles on the same four examples. It permits a replacement but at most three positive weights.
* H4 fits the full convex hull. Its strict gain over B4 requires four positive weights and affine independence. If four points are affinely dependent, a weight vector with four positive entries can move along a dependence that preserves both its sum and fitted point until one weight vanishes.
* Line4 uses the best point on [r3,w]. It retains the ratios within r3. It is an additional post hoc readout of the selection score. The sequential Seq4 baseline starts at the sequential three-point fit and can choose a different fourth example.

Both B4 and Line4 contain r3 and lie in H4. A smaller distance for an intent need not improve its classification. The restricted fixed-pair guarantee of the main paper does not apply to support expansion. This study does not certify when to stop an iterative search.

## Public records

* counts.csv contains numbers of requests grouped by catalog, budget, reference class index and four correctness flags. Each flag equals 1 for a correct label. No request identifiers appear.
* scores.csv reports three timed readouts. line_summary.csv gives the separate untimed comparison. Time fields are milliseconds from an encoded request to a label.
* paired.csv records gains, losses, wrong-to-wrong switches and paired percentile intervals in percentage points. paths.csv gives counts by the three correctness flags T3, B4 and H4, the difference of the two successive gains and geometric diagnostics from the original run. The last two diagnostics about fourth-example availability and distance drops require the original geometry to recompute.
* The aggregate replay reconstructs accuracy and macro recall, pairs of fixes and losses, correctness trajectories and intervals. For the intervals it uses 2,000 within-intent draws in manifest order, with a single NumPy generator seeded 20261219. H4 minus twice B4 plus T3 is the gain contrast on each paired draw. The two budgets are not independent replications. Pool six-catalog requests for accuracy and average the six catalog macro recalls with equal weight. Keep MICCS separate. The intervals condition on the registries and omit method selection.

## Geometry and timing

Use Python 3.13 with the optional numerical dependencies in four/requirements.txt. The synthetic tests do not require a dataset.

    python -m pip install -r four/requirements.txt
    python -B four/test_four.py
    python -B four/regenerate.py --inputs INPUTS --out NEW_DIR
    python -B four/validate_geom.py --inputs INPUTS --out NEW_DIR

The last two commands require authorized embeddings. INPUTS must contain one TASK-BUDGET.npz per entry in revision/public/inputs.csv. Each array must match the recorded byte digest. The file contains class-grouped normalized float64 x, ordered normalized float64 q, class offsets cuts and reference indices gold. NEW_DIR must be a new location. The regeneration script checks all panels against stored input hashes. Add --binding BINDING_ROWS to check the original triples and labels using binding17/rows from the supplement. Local rows contain per-class support indices v, squared scores s and labels pred in order T3, B4, H4, plus line and line_pred for Line4. Keep these local.

For a fresh hardware measurement add --timing --cpu 6 to regeneration on a host supporting that affinity. Each algorithm recomputes the query products and its own selection. Timing uses one thread, three warmed passes and rotated execution order. Report the linear 95th percentile of per-request median times. The separate analysis of Line4 has no standalone timing. The independent coordinate check enumerates active subsets for every changed winner of T3, B4 or H4 and a fixed sample of other cells. It also checks fourth-example selection and the segment score.

The MICCS aggregates follow the data terms and attribution in the repository README.
