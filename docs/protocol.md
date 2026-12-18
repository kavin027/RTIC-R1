# Study protocol

## Data and representation

Full denotes the study registry. Cap-10 limits each intent to at most ten registrations. It does not increase the number in a small class. All methods within a geometric comparison see the same requests and the same registrations. The six exploratory benchmarks and MICCS have distinct evidence status.

| Catalog | Full | Cap-10 | Requests | Preparation |
|---|---:|---:|---:|---|
| BANKING77 | 10,003 | 770 | 3,080 | Official Full and DLNR capped release |
| HWU64 | 8,954 | 640 | 1,076 | Official Full and DLNR capped release |
| SNIPS | 672 | 70 | 224 | Disjoint training subsets |
| KUAKE-QIC | 1,914 | 110 | 345 | Disjoint training subsets |
| Curekart | 599 | 241 | 448 | In-scope HINT3 v2 |
| SOFMattress | 319 | 209 | 248 | In-scope HINT3 v2 |
| MICCS | 1,181 | 170 | 8,800 | Held-out records from the partial training release |

* BANKING77 and HWU64 match reference labels and positions across budgets. Seven query strings per catalog differ. Six HWU registrations match only after folding case. The sensitivity check holds the Full queries fixed.
* For SNIPS and QIC deduplicate before ordering by within-intent text hash. Assign 32 SNIPS requests per intent and up to 32 for QIC to evaluation. Use the next 96 and up to 192 respectively for Full.
* For HINT3 remove repeated queries and training matches, including four SOFMattress queries overlapping Curekart. Cap these two catalogs, SNIPS and QIC by hash order.
* English uses BGE-base-en-v1.5 and QIC uses BGE-base-zh-v1.5. The encoder check uses all-mpnet-base-v2 on BANKING77 and HWU64. The additional five draws per catalog share query texts and may share registrations.
* MICCS covers English, Arabic and Spanish. The source reports model-assisted labels and an audit of 5% of its original training corpus. The official test set was not used. Excluding 11 duplicates and eight development matches leaves 9,981 records. Give each of the 17 intents 20 places, allocate the remaining 841 by largest remainder proportional to remaining counts, and select by within-intent text hash. Ten examples per class are nested in Full. Multilingual E5-small takes the prefix `query: ` on all texts, a limit of 512 tokens, nonpadding mean pooling and L2 normalization.
* The MICCS split, encoder, scoring code and primary criteria were recorded internally before encoding without an external timestamp or analysis-script digest. The criterion was a positive lower 95% endpoint for the Cap-10 interaction and observed advantages over both Near3 and the conditional edge rule. Other comparisons are secondary or exploratory.

## Controls

The four primary cells use nearest or conditional selection with edge or filled scoring. A sequential fit moves from the best point on the first edge to the third vertex. The hybrid allows either that segment or any of the three edges. The capped ablations constrain the candidate pool before selecting vertices.

* Mean uses normalized means. MP16 uses spherical k-means with up to 16 centers per label. W11 weights the eleven nearest embeddings in the full catalog by exp(cosine / 0.03). Subtracting the maximum similarity before exponentiation leaves the decision unchanged.
* Align3 ranks unused examples by positive residual inner product and jointly refits. FW3/FW4 allow revisits using two/three Frank–Wolfe steps from the nearest point. Hull10 runs 24 updates on the ten nearest available examples. It approximates the nearest-hull distance. Seq8 follows the sequential path to at most eight examples.
* The second-point study fixes the anchor and uses up to six nearest examples. Choose the second by proximity, farthest from the anchor, minimum cosine of the two displacements from the query, or minimum segment distance. For squared query-to-anchor distance at most 1e-15, the cosine rule takes the nearest unused example. The common third is nearest outside the union of these pairs. If none exists all use Near3 in that class.
* The third-point study fixes the pair selected by segment distance. Compare proximity, maximum minimum distance from the pair and the best segment from the current fit. Spread changes both choices, first taking the farthest partner and then the maximin third. Use the same nearest pools of size 3, 4, 6, 10 or the whole registry as available.
* [External readouts](../evidence/external-readouts.csv) are historical local adaptations, with matching query IDs and inventory within budget. SCA uses the first example of each of the top five centroid candidates and Qwen2.5-3B-Instruct. InCA uses an external continual learner. DLNR uses dynamic label names. Their retrieval, decoding, output parsing and timing environments can differ. Cross-session latency ratios are inappropriate. See the offline supplement, S1 in round2/Protocols.md, for parsing and replication limits.

## Paired estimates

The six-catalog replay uses anonymized joint outcome frequencies. Its zero code identifies the reference label. Other codes preserve agreement among errors. In miccs_counts.csv each bit string orders NE, NT, RE, RT, with 1 denoting a correct prediction. Group counts preserve both budgets. No text or record identifiers are needed.

For each stratum h of size n_h, draw n_h joint patterns with replacement using their observed frequencies. Use NumPy default_rng(20261216), 10,000 replicates and linear 2.5 and 97.5 percentiles. The 199 benchmark catalog-intent strata and the 17 MICCS strata are handled separately. The exact conditional variance of the interaction in percentage points is

```
d_i = RT_i - RE_i - NT_i + NE_i       (correctness indicators)
Var = (100/n)^2 * sum_h (sum_i d_i^2 - (sum_i d_i)^2 / n_h)
```

For the primary MICCS interaction, analytic SE is 0.314 points and simulation gives 0.312. Decimal ties in the paper use half-up rounding. These intervals condition on the registry and do not address dependence across repeated customers or selection of methods.

## Runtime

Reported times used one AMD Ryzen 9 8945HX CPU thread. Warm each method, rotate order, take the median of three passes per request, then the 95th percentile. Use 128 evenly spaced requests per catalog and all requests for the fixed-pair completion experiment. Repeat both percentiles within each paired resample. Cached scoring includes inner products and geometry. End-to-end measurements start with raw text. Compare timings inside one session only. Index bytes count vectors and distance tables without encoder weights or offsets.
