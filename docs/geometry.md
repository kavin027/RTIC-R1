# Geometry, checks and numerical conventions

The ordered matrix of examples for one label has unit rows. Given the unit query, the kernels use squared distances d and within-class squared distances L. The selected anchor a minimizes d. For a candidate b, project the query onto the segment ab. Keep b with smallest residual and call the fit y. Compare all remaining segments from y, retaining v with smallest residual. Finally project onto the closed triangle a,b,v. The projection may lie on an edge or vertex. Duplicate example indices remain separate.

The reference wrapper uses the same historical mode 4 kernel as the manuscript. It stores a square distance table for each label. Only a few rows are needed for a query, so implementations can also compute these rows on demand.

## Fixed-pair analysis

For a candidate v, the segment gain is the decrease in squared distance from y to the fit along yv. The full gain uses the triangle. The angle factor is the squared sine of the angle between yv and ab. The selected segment maximizes the segment gain. The resulting lower bound for the fraction of optimal improvement uses the angle of the *best triangle completion*. Replacing this angle by the selected angle can fail. The script analysis/sharpness.py implements an explicit choice of the small perturbation used in the proof, including a version restricted to a spherical cap.

The scan keeps the two largest upper bounds with distinct candidate indices. It excludes the selected index before computing the possible improvement for a rival. For a strictly improving first step the analytic bound is attained when h is nonpositive or the plane fit lies inside the triangle. Otherwise, the remaining admissible edge may attain a smaller gain. At a failed check one may enumerate all third points with the first pair fixed. The resulting comparator C is different from a search over all triples.

## Finite precision

* Use float64. If squared segment length is at most 1e-15, retain the first endpoint. For a Gram determinant at most 1e-14 use the three edges. Roundoff may produce a very small negative squared residual.
* For the scan let A be squared first-edge length, D the squared length from y to v, and G the Gram matrix for b-a and v-a. If A, D and det(G) all exceed 1e-12, set m = det(G)/A and use min(max(0,first score),max(0,M)+1e-10) as the upper bound. Otherwise use max(0,first score). M is the maximum of 2sh−s²m on [0,1].
* Require a strictly positive adjusted gap greater than 1e-10 for every rival. The real-arithmetic theorem does not provide a floating-point error bound.
* For direct completion, alpha = (B + A − C)/(2A) − t, where B and C are squared distances from v to a and b. Use 1e-12 guards for small determinants and ambiguous signs. The study used a coordinate-based check and general projection for guarded cases. The original benchmark driver in round2/completion/benchmark.py requires Numba, psutil, threadpoolctl and authorized vector arrays matching revision/public/inputs.csv. Only the array checksums are published here. The independent coordinate reference in revision/numerical uses optional Numba.

When benchmarking, exclude first-call JIT compilation. A query can be certified for the fixed-pair winner even if its best edge or unrestricted winner differs.
