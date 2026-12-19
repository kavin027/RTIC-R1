"""Closed-triangle reference for ordered, unit-normalized binary64 rows.

This literal version evaluates every triple, including unanchored triples.
Large archived panels can instead be checked by the screen in audit.py.
"""

import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cross.public.readouts import coordinate_scores, face


@njit
def exhaustive(d, lengths, x, q):
    """One query-class cell. All faces have coordinates for the QR fallback."""
    if len(x) == 1:
        u = q - x[0]
        return u @ u, u @ u
    if len(x) == 2:
        val = coordinate_scores(x, q, 0, 1, 1)[0]
        return val, val
    a = d.argmin()
    anchored = full = np.inf
    for i in range(len(x) - 2):
        for j in range(i + 1, len(x) - 1):
            for k in range(j + 1, len(x)):
                value = face(d, lengths, i, j, k, x, q)
                if a == i or a == j or a == k:
                    anchored = min(anchored, value)
                full = min(full, value)
    return anchored, full


def distances(x, q):
    lengths = np.maximum(0.0, 2.0 - 2.0 * (x @ x.T))
    np.fill_diagonal(lengths, 0.0)
    return lengths, np.ascontiguousarray(2.0 - 2.0 * (q @ x.T))


def evaluate(x, q, cuts):
    """A and unrestricted exhaustive scores in registry order. Class ties use argmin."""
    x, q = (np.ascontiguousarray(a, dtype=np.float64) for a in (x, q))
    cuts = np.asarray(cuts)
    if (
        x.ndim != 2
        or q.ndim != 2
        or not len(q)
        or x.shape[1] != q.shape[1]
        or cuts.ndim != 1
        or len(cuts) < 2
        or cuts.dtype.kind not in "iu"
        or cuts[0] != 0
        or cuts[-1] != len(x)
        or (cuts[1:] <= cuts[:-1]).any()
    ):
        raise ValueError("Expected query and registry matrices with an ordered partition")
    for z in (x, q):
        if not np.allclose(np.linalg.norm(z, axis=1), 1.0, rtol=0.0, atol=1e-12):
            raise ValueError("Inputs must be finite binary64 unit vectors")
    scores = np.empty((len(q), len(cuts) - 1, 2))
    for c, (lo, hi) in enumerate(pairwise(cuts)):
        v = x[lo:hi]
        lengths, ds = distances(v, q)
        for r in range(len(q)):
            scores[r, c] = exhaustive(ds[r], lengths, v, q[r])
    return scores
