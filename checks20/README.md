# Fixed-vertex controls and sensitivity

The article uses three examples for the main comparison. This directory contains additional retrospective checks for that comparison and for switching the fourth selection objective. The protocol for the latter was fixed after the original four-example results were available. The data are anonymous frequency counts. No encoder or text is needed to run the public checks.

From the project root, with the dependencies in four/requirements.txt installed, run

    python -B checks20/replay.py
    python -B checks20/test_flat.py

The first command reconstructs paired contrasts and intervals. The second inserts an antipodal distractor in an equilateral configuration of unit vectors. The same first edge is optimal for either third example. The two candidate triangles have different interior gains and yield different labels against a single competing point. The segment score finds the improving candidate in either registration order.

## Fourth example

Keep the original joint projection onto the selected triangle. Consider every unused registration in the class. Use one of these selectors.

- L chooses the best line segment from the projected point, the original fourth-example control.
- B selects a fourth example minimizing the best distance over the four triangles. Take the first minimizer.
- X does the same and takes the last minimizer.

The following letter identifies the final score. B is the closest of the four triangles, L fits just the new share and H fits the entire tetrahedron. For example, BH uses B to select and H to classify. T3 is the original MTR-CES score. If no additional example is available, every score equals T3. The class with lowest score wins. Exact ties follow catalog order.

[patterns.csv](patterns.csv) gives the number n of requests per catalog, budget, anonymous reference class and joint correctness pattern. [paired.csv](paired.csv) gives net changes, percentage points, percentile intervals, fixes and losses. Subtract the second method from the first. diffB and diffX are the change in H-minus-B gain on switching from B or X to L as selector. Fix and loss columns do not apply to interactions. The final four rows check capped MICCS after omitting the largest contributor or using the last additional registration draw, using [the earlier frozen draw counts](../contrasts19/draws.csv). Intervals use 10,000 within-class paired draws and condition on the registry. They do not cover selection of analyses. The original fourth-point intervals used 2,000 draws. The new checks use 10,000, so endpoint rounding can differ.

With ordered, authorized arrays matching [the manifest](../revision/public/inputs.csv), replace INPUTS and OUTPUT by their local paths. Use a fresh output directory. The optional --original argument takes the original fourth-point prediction directory from the separate numerical supplement.

    python -B checks20/replace.py INPUTS OUTPUT/rows

The script verifies input hashes. It uses the same frozen triple in each class. It touches reference labels only after producing all predictions for that panel. The private material is unnecessary for aggregate replay. The supplement also supports prediction-by-prediction comparisons. These checks neither fit a new classifier nor measure runtime.
