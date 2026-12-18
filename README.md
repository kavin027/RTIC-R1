# RTIC-R1

**Training-free intent classification with one representative triangle per intent**

RTIC stands for Representative Triangle Intent Classifier. R1 selects one triangle per query and intent. It scans the available labeled examples for each intent. Up to three contribute to the final fit. The winner has the smallest squared Euclidean distance to the selected hull.

This release accompanies the manuscript by Lei Zhang. It contains a vector-based classifier, the matched scoring kernels, tests, aggregate evidence and numerical checks. The code works offline once its dependencies are installed.

## Quick start

Use Python 3.11–3.13 with NumPy. The replay was checked with Python 3.13 and NumPy 2.2.1.

```sh
git clone --branch v1.0.0 https://github.com/kavin027/RTIC-R1.git
cd RTIC-R1
python -m pip install -r requirements.txt
python -B example.py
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
```

| Command | What it checks |
|---|---|
| cross/public/verify.py | Six benchmarks, two budgets, matched predictions, per-catalog differences and paired intervals |
| analysis/miccs.py | MICCS four cells, paired fixes and losses, pooled accuracy, macro recall, intervals and analytic standard error |
| analysis/compare.py | Six-catalog accuracy comparisons against the three local external adaptations |
| analysis/sharpness.py | Forty numerical constructions for the fixed-pair theorem, including ties and near equality |

On the 8,800 MICCS Cap-10 requests the direct difference is 179 correct predictions or 2.03 percentage points. Conditional selection leads by 55 decisions on edges. The gain from adding the triangle interior is therefore larger by 124 signed units, or 1.41 points with a paired 95% interval of [0.80, 2.01]. The calibration of this interval conditions on the registry.

## From paper to code

* [Public interface](rtic/__init__.py) calls [the original scoring function](cross/public/readouts.py) with mode 4. It searches all registered examples. A residual inner-product heuristic sometimes called G1 in earlier work is a different control.
* [Matched kernels](revision/public/kernels.py) return scores for two selectors and three fitting regions. Use `model.compare(q)` for a readable dictionary. `NE` and `RE` use edges, `NS` and `RS` use sequential fitting, `NT` and `RT` use filled triangles. N takes the three nearest examples and R uses conditional segment searches.
* `model.certificate(q)` returns a winner, a sufficient check and an adjusted margin. A pass concerns exhaustive third-point completion for the **same first pair**. It cannot certify the true label or agreement with unrestricted search. See [numerical implementation](docs/geometry.md).
* [Study protocol and limitations](docs/protocol.md) describes budgets, encoders, controls, resampling and timing. The aggregate replay runs without the original data. Independent re-encoding and hardware timing require source corpora and hardware. Full offline audits and figure inputs are documented in the manuscript supplement.

## Data scope

Only aggregate counts and method summaries are provided here. This repository omits source text, per-request IDs, raw model outputs, weights and embeddings. Obtain the original corpora from their authors under the corresponding terms. The MICCS aggregates in [analysis](analysis) refer to the [J&T Express public partial training release](https://github.com/JTExpress-MICCS/MICCS/tree/cd2cb56b9dea5dd4e3177701f8baf56dcdb4e30d), described by [He et al.](https://aclanthology.org/2026.emnlp-industry.121/). Each record was converted to correctness indicators, grouped by stratum and counted. The source is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The same terms apply to any derivative MICCS data here.
