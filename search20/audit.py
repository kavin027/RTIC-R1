"""Audit a frozen nested-search archive with the corrected closed-face solver."""

import argparse
import hashlib
import sys
from itertools import pairwise
from pathlib import Path

import numpy as np
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anchor19.geometry import load, panels

from cross.public.readouts import THIN, choose, face, guarded
from search20.replay import HERE, METHODS, MINIMA, STATS, TOL, read
from search20.search import distances, exhaustive


@njit
def screen(lengths, duplicates, freq):
    """One pass over each class. freq counts requests taking each vertex as anchor."""
    n = len(lengths)
    b = np.full(3, np.inf)
    c = np.zeros(10, np.int64)
    for i in range(n - 1):
        for j in range(i + 1, n):
            u = lengths[i, j]
            if not duplicates[i, j]:
                b[0] = min(b[0], u)
            for k in range(j + 1, n):
                v, w = lengths[i, k], lengths[j, k]
                cross = 0.5 * (u + v - w)
                det = u * v - cross * cross
                repeat = duplicates[i, j] or duplicates[i, k] or duplicates[j, k]
                risk = guarded(u, v, w)
                c[0] += 1
                c[1] += repeat
                c[2] += det <= 1.0e-14
                c[3] += not repeat and det <= 1.0e-14
                c[4] += risk
                c[5] += not repeat and risk
                c[6] += not repeat and det <= THIN * (u + v) ** 2
                c[7] += not repeat and det <= 1.0e-12
                if risk:
                    c[8] += freq[i] + freq[j] + freq[k]
                if not repeat:
                    b[1] = min(b[1], det)
                    b[2] = min(b[2], det / (u + v) ** 2 if u + v > 0 else 0.0)
    c[9] = c[4] * freq.sum()
    return c, b


@njit(parallel=True)
def literal(ds, lengths, x, q, rows):
    result = np.empty((len(rows), 2))
    for t in prange(len(rows)):
        r = rows[t]
        result[t] = exhaustive(ds[r], lengths, x, q[r])
    return result


@njit(parallel=True)
def first_pair(ds, lengths, x, q):
    scores = np.empty((len(ds), 2))
    for r in prange(len(ds)):
        d = ds[r]
        score, a, b, _ = choose(d, lengths, 4, 6, x, q[r])
        best = np.inf
        for j in range(len(x)):
            if j != a and j != b:
                best = min(best, face(d, lengths, a, b, j, x, q[r]))
        scores[r, 0] = score
        scores[r, 1] = best
    return scores


def audit(src, archive, row, full, expected_hash):
    x, q, cuts, gold = load(src, row)
    for a in (x, q):
        if a.dtype != np.float64 or not np.allclose(
            np.linalg.norm(a, axis=1), 1.0, atol=1e-12, rtol=0.0
        ):
            raise ValueError("Expected binary64 unit vectors")
    with np.load(archive, allow_pickle=False) as z:
        old = z["score"]
        score_hash = hashlib.sha256(old.tobytes()).hexdigest()
        if old.dtype != np.float64 or score_hash != expected_hash:
            raise ValueError(f"Historical score digest mismatch in {archive.name}")
        for key, a in (
            ("cuts", cuts),
            ("gold", gold),
            ("methods", METHODS),
            ("pred", old.argmin(1)),
        ):
            np.testing.assert_array_equal(z[key], a)
        counts = z["candidates"]
    n, m = len(q), len(cuts) - 1
    assert old.shape == (n, m, 4) and np.isfinite(old).all() and min(np.diff(cuts)) >= 3
    new = old.copy()
    stats = np.empty((m, len(STATS)), np.int64)
    minima = np.empty((m, len(MINIMA)))
    recomputed = np.zeros((n, m), bool)
    near = np.zeros(n, bool)
    for method in (2, 3):
        s = np.sort(old[:, :, method], axis=1)
        near |= s[:, 1] - s[:, 0] <= TOL
    check = near.copy()
    check[[0, -1]] = True
    for c, (lo, hi) in enumerate(pairwise(cuts)):
        v = x[lo:hi]
        lengths, ds = distances(v, q)
        _, identity = np.unique(v, axis=0, return_inverse=True)
        dup = identity[:, None] == identity[None, :]
        freq = np.bincount(ds.argmin(1), minlength=len(v))
        stats[c], minima[c] = screen(lengths, dup, freq)
        new[:, c, :2] = first_pair(ds, lengths, v, q)
        # For any flagged class, recompute all minima from scratch, allowing
        # increases and decreases. For clean classes the archived expressions
        # for all edges and all admissible plane projections are unchanged.
        flagged = bool(stats[c, 1:8].any()) or minima[c, 0] <= 1.0e-12
        if full or flagged or row["budget"] == "cap10":
            recomputed[:, c] = True
        else:
            recomputed[:, c] = check
        ids = np.flatnonzero(recomputed[:, c])
        new[ids, c, 2:] = literal(ds, lengths, v, q, ids)
        if not flagged:
            np.testing.assert_allclose(new[ids, c, 2:], old[ids, c, 2:], rtol=0.0, atol=1.0e-12)
        if flagged:
            print(src.name, c, "flagged", stats[c], flush=True)
    assert n * stats[:, 0].sum() == counts[-1]
    assert np.isfinite(new).all() and np.diff(new, axis=2).max() <= TOL
    return {
        "old": old,
        "new": new,
        "stats": stats,
        "minima": minima,
        "recomputed": recomputed,
        "gold": gold,
        "cuts": cuts,
        "score_sha256": score_hash,
    }


def main():
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--full", action="store_true", help="Also re-enumerate every clean Full cell")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    hashes = {(r["task"], r["budget"]): r["score_sha256"] for r in read(HERE / "panels.csv")}
    for name, row in panels():
        result = audit(
            args.inputs / name,
            args.archive / name,
            row,
            args.full,
            hashes[row["task"], row["budget"]],
        )
        old, new = result["old"], result["new"]
        with (args.out / name).open("xb") as stream:
            np.savez_compressed(stream, **result)
        print(
            name,
            "cells",
            result["recomputed"].sum(),
            "max abs",
            np.abs(old - new).max(axis=(0, 1)),
            "changed labels",
            (old.argmin(1) != new.argmin(1)).sum(axis=0),
            flush=True,
        )


if __name__ == "__main__":
    main()
