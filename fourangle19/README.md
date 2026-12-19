# The angle bound for a fixed fourth example

This retrospective check uses each request, intent and registration budget as one cell. The six benchmark catalogs are pooled by cell count. MICCS stays separate. The same requests appear under both budgets.

## Read the numerical results

Run these commands from the code root. The aggregate replay requires only NumPy.

    python -B fourangle19/replay.py
    python -B fourangle19/replay.py --cells ../bounds19/four

The first command rebuilds `summary.csv` from `bins.csv`, checks coverage against `four/paths.csv` and checks the fix/loss counts in `switches.csv` against `four/line_summary.csv`. It verifies consistency of the recorded extrema and sums. The second additionally recomputes both inequalities and the bins from all 956,582 available triples in the offline supplement. It has no access to individual predictions.

Each supplementary `TASK-BUDGET.npz` contains three aligned float64 arrays sorted together in ascending order by `kappa`, then `delta_hull`, then `delta_line`. The files contain no request, class or example identifiers, labels, embeddings, or original row positions. The 448 Curekart cells without a fourth example per budget keep the T3 score and contribute only to the total coverage count.

## Scores and bound

Let r be the Euclidean projection of q onto the selected closed triangle T3. The original selector chooses the unused w minimizing squared distance to [r,w], with registration order breaking exact ties. Fix that w for both readouts. Write D for squared Euclidean distance to the indicated set.

* G = `delta_hull` = D(T3) − D(H4), where H4 is the convex hull of T3 and w.
* L = `delta_line` = D(T3) − D(Line4), where Line4 is [r,w].
* K = `kappa` = ‖P⊥(w−r)‖² / ‖w−r‖². P⊥ projects onto the orthogonal complement of the space parallel to the affine hull of T3. The whole triangle determines this span, even when r is on an edge.

For x in T3, the gain at (1−s)x + sw is at most 2s⟨q−r,w−r⟩ − s²K‖w−r‖². This follows from ⟨q−r,x−r⟩ ≤ 0 and dropping the squared component parallel to T3. The segment step Ks attains K times this upper bound. Maximizing over feasible s and x gives KG ≤ L ≤ G. Equality at the lower bound can occur even with positive gain. For example, if both affine projections are interior and the four points are affinely independent, the parallel component cancels at the hull projection and the segment step is optimal.

A collinear triangle uses its line span. For a singleton triangle K is 1 for a nonzero direction. A zero direction has K = 0 and no gain. The numerical implementation uses a pivoted, reorthogonalized basis of at most two directions. It treats a second direction of length at most max(2, dimension) times machine epsilon times the leading length as dependent. The zero-direction test uses the same relative tolerance against the largest of that leading length, ‖w‖ and ‖r‖. No available cell in these panels met either degeneracy condition.

## Table definitions

The absolute tolerance is 10⁻¹⁰ in squared-distance units. It has no role in choosing examples or predictions. The largest raw lower and upper overshoots were 2.57 × 10⁻¹⁵ and 1.56 × 10⁻¹⁵ or less.

* `summary.csv` counts violations over all available cells. All tightness and retention statistics use only G > 10⁻¹⁰. A tight cell satisfies |L − KG| ≤ 10⁻¹⁰. A loose cell has L − KG > 10⁻¹⁰. Slack is L − KG and gap is G − L. Fields ending in `_loose` condition on loose cells and are blank when none occur. Mean retention averages L/G over cells. Pooled retention divides the sum of L by the sum of G.
* `bins.csv` uses band 0 for G ≤ 10⁻¹⁰ and excludes it from retention ratios. Bands 1–6 use K in [0, .5), [.5, .75), [.75, .90), [.90, .95), [.95, .99), [.99, 1]. Only nonempty bands appear. Divide `sum_retention` by `n` for a positive-gain band's mean retention.
* `switches.csv` counts changes from Line4 to H4 by request. The gap and retention sums refer to the class that H4 predicted when the labels differed. Divide by `switched` for mean gap and by `positive` for mean retention when those denominators are nonzero. Winner-conditioned geometry requires local vectors to regenerate. It cannot be inferred from the sorted triples.

On MICCS Cap-10, 149,562 of 149,564 positive-gain cells met the lower bound within tolerance. Across the positive-gain group, Line4 averaged 95.77% retention. For the 35 changed predictions the H4 winners retained 89.24% on average. H4 fixed 12 errors, lost 12 correct predictions and changed an incorrect label to another incorrect label on 11 requests. This bound concerns the selected fourth example within one intent. It gives no classification guarantee or comparison to a globally optimal set of four examples.

## Regenerate from authorized embeddings

Use Python 3.13 and the numerical environment in `four/requirements.txt`. The synthetic checks require no data.

    python -B fourangle19/test_angle.py
    python -B fourangle19/regenerate.py --inputs INPUTS --out NEW_DIR
    python -B fourangle19/replay.py --cells NEW_DIR/cells

The input contract and array hashes are those of `four/regenerate.py` and `revision/public/inputs.csv`. Each local `TASK-BUDGET.npz` has normalized float64 embeddings `x` and `q`, class offsets `cuts` and reference indices `gold`. Use an unused output directory. The script recomputes the original batch support and hull scores, evaluates the segment in embedding coordinates, and reads reference labels after predictions. For a comparison against existing frozen records, add `--rows ROWS` pointing to the rows directory from `four/regenerate.py`. Selection ties can depend on floating-point matrix products.

The local check enumerates active subsets by independent least squares for both competing winners whenever Line4 and H4 differ and for ten evenly spaced requests per panel with each class index equal to the request index modulo the number of classes. In the recorded run, 294 cells passed this check with maximum discrepancy below 4.0 × 10⁻¹⁵. All 28,442 request-budget rows matched the original T3, B4, H4 and Line4 predictions. The regenerated tables and sorted triples contain no support indices or per-request predictions. The MICCS attribution and usage terms in the repository README apply.
