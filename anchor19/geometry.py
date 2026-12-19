"""Exhaustive anchor-conditioned search on ordered, unit-normalized vectors."""

import argparse
import csv
import hashlib
from pathlib import Path
import sys

import numpy as np
from numba import njit, prange

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "cross/public"))
from readouts import choose, face, segment

COLUMNS = ("nearest", "segment", "selected", "completion", "anchored", "kappa")
MANIFEST = CODE / "revision/public/inputs.csv"


@njit
def optimal_angle(x, a, j, k):
    """Compute (1 + cos phi)/2 from displacements, independently of Gram scores."""
    if j < 0 or k < 0:
        return np.nan
    u = x[j] - x[a]
    v = x[k] - x[a]
    nu = np.sqrt(u @ u)
    nv = np.sqrt(v @ v)
    if min(nu, nv) == 0.0:
        return np.nan
    cosine = (u @ v) / (nu * nv)
    return 0.5 * (1.0 + min(1.0, max(-1.0, cosine)))


@njit
def one(d, lengths, x, q):
    """Return five squared residuals and the optimal pair's angle factor."""
    selected, a, b, _ = choose(d, lengths, 4, 6, x, q)
    if len(d) < 3:
        return d[a], selected, selected, selected, selected, np.nan
    edge = segment(d[a], d[b], lengths[a, b])[0]
    # Independent minima, so an ordering failure remains observable.
    anchored = np.inf
    completion = np.inf
    first = second = -1
    for j in range(len(x) - 1):
        if j == a:
            continue
        for k in range(j + 1, len(x)):
            if k == a:
                continue
            score = face(d, lengths, a, j, k, x, q)
            if score < anchored:
                anchored, first, second = score, j, k
            if (j == b or k == b) and score < completion:
                completion = score
    factor = optimal_angle(x, a, first, second)
    return d[a], edge, selected, completion, anchored, factor


@njit(parallel=True)
def batch(distances, lengths, x, q):
    scores = np.empty((len(q), 6))
    for i in prange(len(q)):
        scores[i] = one(distances[i], lengths, x, q[i])
    return scores


def evaluate(x, q, cuts):
    """Scores by query, class and COLUMNS. No labels enter selection or scoring."""
    x, q = (np.ascontiguousarray(z, dtype=np.float64) for z in (x, q))
    cuts = np.asarray(cuts)
    if (x.ndim != 2 or q.ndim != 2 or len(q) == 0
            or x.shape[1] != q.shape[1] or x.shape[1] == 0):
        raise ValueError("Expected two nonempty matrices of the same width")
    if (cuts.ndim != 1 or cuts.dtype.kind not in "iu" or len(cuts) < 2
            or cuts[0] != 0 or cuts[-1] != len(x) or np.any(cuts[1:] <= cuts[:-1])):
        raise ValueError("cuts must partition all rows into nonempty classes")
    for z in (x, q):
        if not np.allclose(np.linalg.norm(z, axis=1), 1.0, rtol=0, atol=1e-12):
            raise ValueError("Expected finite binary64 unit vectors")
    out = np.empty((len(q), len(cuts) - 1, len(COLUMNS)))
    for c, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        v = x[lo:hi]
        lengths = np.maximum(0.0, 2.0 - 2.0 * (v @ v.T))
        np.fill_diagonal(lengths, 0.0)
        distances = np.ascontiguousarray(2.0 - 2.0 * (q @ v.T))
        out[:, c] = batch(distances, lengths, v, q)
    return out


def panels(manifest=MANIFEST):
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            yield row["task"] + "-" + row["budget"] + ".npz", row


def load(path, row):
    """Match ordered input bytes to the frozen panel before scoring."""
    arrays = []
    with np.load(path, allow_pickle=False) as z:
        for name in ("x", "q", "cuts", "gold"):
            a = np.ascontiguousarray(z[name])
            if hashlib.sha256(a.tobytes()).hexdigest() != row[name]:
                raise ValueError(f"Hash mismatch for {path.name} {name}")
            arrays.append(a)
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True,
                        help="Empty local output directory. Keep score files private.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    args.private.mkdir(exist_ok=True, parents=True)
    if any(args.private.iterdir()):
        parser.error("Choose an empty directory for the private results")
    for name, row in panels(args.manifest):
        x, q, cuts, gold = load(args.inputs / name, row)
        scores = evaluate(x, q, cuts)
        np.savez(args.private / name, scores=scores, gold=gold, cuts=cuts, columns=COLUMNS)
        print(name, scores.shape[:2], flush=True)


if __name__ == "__main__":
    main()
