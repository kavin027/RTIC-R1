"""Independent, label-free audit of the three nested distance readouts.

Use --inputs and --out as in regenerate.py after all panels complete. This script
does not import experiment code or use squared-distance Gram formulas. It
enumerates active sets, projects by least squares in embedding coordinates,
and separately scans all allowed fourth vertices. All discrepancies are in
units of squared Euclidean distance. No files are written.
"""

from pathlib import Path
from itertools import combinations
import os
import argparse
import csv
import hashlib

CODE = Path(__file__).resolve().parents[1]
for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np

ATOL = 1e-9  # audit tolerance, never used for prediction or selection


def check(ok, context):
    if not ok:
        raise ValueError(context)


def project(x, q):
    """Return ABC, best <=3 of ABCD, full distances, and ABC projection."""
    scores = np.full(3, np.inf)
    y = None
    for m in range(1, len(x) + 1):
        for ids in combinations(range(len(x)), m):
            z = x[list(ids)]
            if m == 1:
                p = z[0]
            else:
                # A dependent subset cannot require all its members. Its
                # affinely independent subsets have already been evaluated.
                a, _, rank, _ = np.linalg.lstsq((z[1:] - z[0]).T, q - z[0], rcond=None)
                if rank < m - 1:
                    continue
                w = np.r_[1.0 - a.sum(), a]
                if w.min() < -1e-12:
                    continue
                w = np.maximum(0.0, w)
                p = (w / w.sum()) @ z
            r = q - p
            cost = r @ r
            if ids[-1] < 3 and cost < scores[0]:
                scores[0], y = cost, p
            if m <= 3:
                scores[1] = min(scores[1], cost)
            scores[2] = min(scores[2], cost)
    return scores, y


def fourth_gap(x, q, ids, y):
    """Regret of recorded fourth vertex under independent clipped line search."""
    if len(x) == 3:
        return 0.0, float((q - y) @ (q - y))
    u = x - y
    r = q - y
    denom = np.einsum("ij,ij->i", u, u)
    t = np.divide(u @ r, denom, out=np.zeros_like(denom), where=denom > 0)
    res = r - np.clip(t, 0.0, 1.0)[:, None] * u
    vals = np.einsum("ij,ij->i", res, res)
    vals[ids[:3]] = np.inf
    return vals[ids[3]] - vals.min(), vals[ids[3]]


def audit(h, inputs, out):
    name = h["task"] + "-" + h["budget"] + ".npz"
    with np.load(out / "rows" / name, allow_pickle=False) as f:
        v, s, pred = [f[k] for k in ("v", "s", "pred")]
        line, line_pred = f["line"], f["line_pred"]
    with np.load(inputs / name, allow_pickle=False) as f:
        x, q, cuts = [f[k] for k in ("x", "q", "cuts")]
    for key, a in zip(("x", "q", "cuts"), (x, q, cuts)):
        check(
            hashlib.sha256(a.tobytes()).hexdigest() == h[key], (name, key, "input hash")
        )
    n, k = len(q), len(cuts) - 1
    check(
        line.shape == (n, k) and np.array_equal(line.argmin(1), line_pred),
        (name, "line prediction"),
    )
    check(
        np.all(line >= s[:, :, 2] - ATOL) and np.all(line <= s[:, :, 0] + ATOL),
        (name, "line bounds"),
    )
    check(
        v.shape == (n, k, 4) and s.shape == (n, k, 3) and pred.shape == (n, 3),
        (name, "shape"),
    )
    check(
        np.issubdtype(v.dtype, np.integer) and np.issubdtype(pred.dtype, np.integer),
        (name, "index type"),
    )
    check(
        cuts[0] == 0 and cuts[-1] == len(x) and np.diff(cuts).min() >= 3, (name, "cuts")
    )
    check(
        np.isfinite(s).all()
        and s.min() >= -ATOL
        and np.max(np.diff(s, axis=2)) <= ATOL,
        (name, "non-nested"),
    )
    check(
        np.array_equal(s.argmin(axis=1), pred),
        (name, "predictions inconsistent with scores"),
    )
    changed = np.flatnonzero(np.any(pred != pred[:, :1], axis=1))
    cells = {(int(i), int(c)) for i in changed for c in pred[i]}
    # Ten predetermined evenly spaced requests per panel. Recheck both the
    # first method's winner and a class cycling independently of outcomes.
    for j, i in enumerate(np.linspace(0, n - 1, min(10, n), dtype=int)):
        cells.add((int(i), int(pred[i, 0])))
        cells.add((int(i), j % k))
    max_err = np.zeros(5)
    for i, c in sorted(cells):
        z = x[cuts[c] : cuts[c + 1]].astype(float, copy=False)
        ids = v[i, c].astype(int)
        if len(z) == 3:
            check(ids[3] == -1, (name, i, c, "fourth sentinel"))
            ids = ids[:3]
        check(
            ids.min() >= 0 and ids.max() < len(z) and len(set(ids)) == len(ids),
            (name, i, c, "indices", ids),
        )
        ref, y = project(z[ids], q[i])
        gap, line_value = fourth_gap(z, q[i], ids, y)
        err = np.r_[np.abs(ref - s[i, c]), gap, abs(line_value - line[i, c])]
        check(
            np.all(err <= ATOL),
            (name, i, c, "distance or selection error", err, ref, s[i, c]),
        )
        max_err = np.maximum(max_err, err)
    print(
        name,
        "changed",
        len(changed),
        "cells",
        len(cells),
        "max_err",
        max_err,
        flush=True,
    )
    return n, len(changed), len(cells), max_err


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="Existing output from regenerate.py"
    )
    args = parser.parse_args()
    with (CODE / "revision/public/inputs.csv").open(encoding="ascii", newline="") as f:
        out = [audit(h, args.inputs, args.out) for h in csv.DictReader(f)]
    print(
        "PASS panels",
        len(out),
        "request-budget rows",
        sum(a[0] for a in out),
        "changed",
        sum(a[1] for a in out),
        "cells",
        sum(a[2] for a in out),
        "worst errors [ABC, B4, H4, fourth regret, line]",
        np.max([a[3] for a in out], axis=0),
    )
