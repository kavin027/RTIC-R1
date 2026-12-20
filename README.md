# MTR-CES (RTIC-R1 codebase)

**Complementary Example Selection for Multi-Triangle Intent Classification with Frozen Encoders**

MTR-CES stands for Multi-Triangle Representation and Complementary Example Selection. The RTIC class and R1 keys remain available for compatibility. Each request selects a single representative triangle for each intent from its registered examples. Two segment searches choose the partners of the nearest example and a joint projection scores the resulting hull. Three is the minimum support allowing a filled triangle. A larger support can give better predictions.

Version 1.5.0 adds [three selectors crossed with three readouts](fw21/README.md). It reconstructs the two actual Frank–Wolfe trials for each class and keeps the chosen support fixed when comparing edges, sequential interpolation and joint projection. A second implementation checks every score in coordinates. The [grouped replay](fw21/replay.py) verifies the classification and risk comparisons, including paired intervals, without model weights or text. The new comparisons are retrospective. The classifier is unchanged.

The [order check](order21/README.md) interchanges the last two vertices only after selection. [Supplementary summaries](fw21/additional/README.md) cover per-class outcomes, the roles of competing classes and exposure to reassignment.

Version 1.4.0 supplies a [coordinate-aware exhaustive reference](search20/README.md), [the fixed-pair selector and readout experiment](cross20/README.md) and [reverse selection for the fourth vertex](checks20/README.md). The original classifier and prespecified comparison remain fixed. The new evidence addresses how to select partners when edge distances are tied. The later E-then-S tie check is an exploratory follow-up.

Version 1.3.0 adds [the first-partner bound](anchor19/README.md), [the fourth-share bound](fourangle19/README.md) and [matched classification contrasts](contrasts19/README.md). These are retrospective analyses on fixed data. They leave the classifier unchanged. The two partner scans and the triangle fit appeared in the [earlier RTIC release](https://github.com/kavin027/RTIC/tree/kais-submission-v3). RTIC-Seq studies stopping a variable-length sequence. Here the classifier selects one triple per class and refits all its weights.

Version 1.2.0 adds the matched fourth-example controls and retains the numerical corrections introduced in 1.1.0. The original v1.0.0 is retained for historical reproduction. A small determinant alone cannot justify using edges only. The old public implementation can report a successful certificate for the wrong fixed-pair winner. Details and scope are in [geometry.md](docs/geometry.md).

This release accompanies the manuscript by Lei Zhang. It contains a vector-based classifier, the matched scoring kernels, tests, aggregate evidence and numerical checks. The code works offline once its dependencies are installed.

## Quick start

The basic classifier needs only NumPy. The nine-cell replay also uses pandas. The commands below also run synthetic geometry tests, which use Numba and SciPy. They were checked with Python 3.13 and NumPy 2.2.1.

```sh
git clone --branch v1.5.0 https://github.com/kavin027/RTIC-R1.git
cd RTIC-R1
python -m pip install -r four/requirements.txt -r fw21/requirements.txt
python -B example.py
python -B fw21/replay.py
python -B fw21/ledger.py
python -B fw21/ties.py
python -B order21/run.py
python -B fw21/test_paths.py
python -B search20/replay.py
python -B search20/test_search.py
python -B cross20/replay.py
python -B cross20/followup.py
python -B cross20/test_cross.py
python -B checks20/replay.py
python -B checks20/test_flat.py
python -B -m unittest discover -s tests -v
```

```python
from rtic import RTIC

model = RTIC({
    "intent_A": [[1,0,0], [0,1,0], [0,0,1], [1,0,1]],
    "intent_B": [[-1,0,0], [0,-1,0], [0,0,-1]]
})
q = [1,2,3]
decision = model.classify(q)
print(decision.label, decision.vertices["intent_A"])  # intent_A (2, 1, 3)
model.add("intent_C", [q])
print(model.classify(q).label)                         # intent_C
```

These toy coordinates illustrate the API. For real requests, embed each registered sentence and each query with the same frozen encoder and preprocessing. Supply one finite nonzero vector per sentence. The interface normalizes vectors, caches within-class distances and uses insertion order for exact ties. Indices start at zero within each intent. Adding an intent leaves existing representations intact, but a new label can win an old request.

## Replicate the reported comparisons

Run these commands from the repository root without Python optimization flags.

```sh
python -B cross/public/verify.py
python -B analysis/miccs.py
python -B analysis/compare.py
python -B analysis/sharpness.py
python -B four/replay.py
python -B anchor19/replay.py
python -B fourangle19/replay.py
python -B contrasts19/replay.py
```

| Command | What it checks |
|---|---|
| cross/public/verify.py | Six benchmarks, two budgets, matched predictions, per-catalog differences and paired intervals |
| analysis/miccs.py | MICCS four cells, paired fixes and losses, pooled accuracy, macro recall, intervals and analytic standard error |
| analysis/compare.py | Six-catalog accuracy comparisons against the three local external adaptations |
| analysis/sharpness.py | Forty numerical constructions for the fixed-pair theorem, including ties and near equality |
| four/replay.py | Four fixed-support readouts, paired counts and stratified intervals |

On the 8,800 MICCS Cap-10 requests the direct difference is 179 correct predictions or 2.03 percentage points. Conditional selection leads by 55 decisions on edges. The gain from adding the triangle interior is therefore larger by 124 signed units, or 1.41 points with a paired 95% interval of [0.80, 2.01]. The calibration of this interval conditions on the registry.

On the same MICCS Cap-10 requests, joint fitting of the Frank–Wolfe support narrows the difference to 55 correct decisions. The interaction falls to 18 signed units (0.20 points, paired 95% interval [−0.16, 0.58]). Differences between completed classifiers and interactions answer different questions. The [full grid](fw21/README.md) separates them for both budgets.

## From paper to code

* [Nine-cell study](fw21/score.py) computes all three readouts on the nearest, Frank–Wolfe and CES supports. [Aggregate files](fw21/README.md) identify results by comparison name. Table numbers in older subdirectories refer to historical drafts.
* [Public interface](rtic/__init__.py) calls [the corrected scoring function](cross/public/readouts.py) with mode 4. It searches all registered examples. A residual inner-product heuristic sometimes called G1 in earlier work is a different control.
* [Matched kernels](revision/public/kernels.py) return scores for two selectors and three fitting regions. Use `model.compare(q)` for a readable dictionary. `NE` and `RE` use edges, `NS` and `RS` use sequential fitting, `NT` and `RT` use filled triangles. N takes the three nearest examples and R uses conditional segment searches.
* `model.certificate(q)` returns a winner, a sufficient check and an adjusted margin. A pass concerns exhaustive third-point completion for the **same first pair**. It cannot certify the true label or agreement with unrestricted search. See [numerical implementation](docs/geometry.md).
* [Study protocol and limitations](docs/protocol.md) describes budgets, encoders, controls, resampling and timing. The aggregate replay runs without the original data. Independent re-encoding and hardware timing require source corpora and hardware. Full offline audits and figure inputs are documented in the manuscript supplement.

## Reassignment control

Run `python -B binding17/validate.py` for the aggregate reassignment checks. See [design.md](binding17/design.md) for the frozen exchange procedure. Use `python -B binding17/run.py --inputs INPUTS --out NEW_ROWS` with authorized ordered arrays matching revision/public/inputs.csv and Numba installed. For offline verification of per-request results use the manuscript supplement. Its binding17/replay.py also checks the exact donor permutations. This repository contains the generators, aggregate results and tests only.

## Fourth-example study

[Fourth-example contrasts and geometry tests](four/README.md) separate replacing a vertex (B4), adding only a fourth share (Line4) and refitting all four shares (H4). T3 is the original MTR-CES classifier. The controls do not modify the public classification API or the domain of the fixed-pair certificate. The manuscript supplement includes anonymous timing and prediction rows.

## Data scope

Only aggregate counts and method summaries are provided here. This repository omits source text, per-request IDs, raw model outputs, weights and embeddings. Obtain the original corpora from their authors under the corresponding terms. The MICCS aggregates in [analysis](analysis) refer to the [J&T Express public partial training release](https://github.com/JTExpress-MICCS/MICCS/tree/cd2cb56b9dea5dd4e3177701f8baf56dcdb4e30d), described by [He et al.](https://aclanthology.org/2026.emnlp-industry.121/). Each record was converted to correctness indicators, grouped by stratum and counted. The source is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The same terms apply to any derivative MICCS data here.
