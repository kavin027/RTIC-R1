"""Recompute fixed-support angle statistics from authorized local vectors."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import sys

for key in ("OMP", "OPENBLAS", "MKL", "NUMBA", "NUMEXPR", "BLIS"):
    os.environ[key + "_NUM_THREADS"] = "1"

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from four import regenerate as four
from four.validate_geom import project
from fourangle19.geometry import evaluate
from fourangle19.replay import ATOL, export, replay, summaries, write


def panels():
    with (CODE / "revision/public/inputs.csv").open(encoding="ascii", newline="") as f:
        return list(csv.DictReader(f))


@njit
def measure(ds, L, x, qs, ids, scores, values):
    """Reconstruct r3 from the selected triangle and evaluate each fixed w."""
    for row in range(len(qs)):
        i, j, k, l = ids[row]
        if l < 0:
            values[row] = (0.0, -1.0, 0.0, scores[row, 0], scores[row, 0])
            continue
        u, v = four.weights(ds[row], L, x, qs[row], i, j, k)
        r = x[i] + u * (x[j] - x[i]) + v * (x[k] - x[i])
        kap, rank, zero, tri, line = evaluate(qs[row], x[i], x[j], x[k], r, x[l])
        values[row] = (kap, float(rank), 1.0 if zero else 0.0, tri, line)


def verify_records(path, ids, scores, labels, line):
    """Compare against frozen four-point rows, including Line4 if available."""
    with np.load(path, allow_pickle=False) as rows:
        np.testing.assert_array_equal(ids, rows["v"])
        np.testing.assert_allclose(scores, rows["s"], rtol=0.0, atol=ATOL)
        np.testing.assert_array_equal(labels, rows["pred"])
        if "line" in rows:
            np.testing.assert_allclose(line, rows["line"], rtol=0.0, atol=ATOL)
            np.testing.assert_array_equal(line.argmin(1), rows["line_pred"])


def compute(h, inputs, rows=None):
    """Run the original batch selector and four-point readouts without labels."""
    name = h["task"] + "-" + h["budget"] + ".npz"
    x, qs, cuts = four.load(inputs, h)
    off, dist = four.prep(x, cuts)
    shape = len(qs), len(cuts) - 1
    ids = np.empty((*shape, 4), dtype="i4")
    scores = np.empty((*shape, 3))
    values = np.empty((*shape, 5))
    for cls, (a, b) in enumerate(zip(cuts, cuts[1:])):
        ds = np.ascontiguousarray(2.0 - 2.0 * (qs @ x[a:b].T))
        L = dist[off[cls]:off[cls + 1]].reshape(b - a, b - a)
        four.audit(ds, L, x[a:b], qs, ids[:, cls], scores[:, cls])
        measure(ds, L, x[a:b], qs, ids[:, cls], scores[:, cls], values[:, cls])
    if not np.isfinite(values).all() or not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    kappa, rank, zero, tri, line = np.moveaxis(values, -1, 0)
    np.testing.assert_allclose(tri, scores[:, :, 0], atol=ATOL, rtol=0.0)
    available = np.diff(cuts) > 3
    if not ((rank >= 0) == available[None, :]).all():
        raise ValueError((name, "coverage mismatch"))
    pred = scores.argmin(1)
    winner = line.argmin(1)
    if rows:
        verify_records(rows / name, ids, scores, pred, line)
    # Cover both competing winners at each prediction switch. This independent
    # check enumerates active subsets by least squares in the original space.
    switches = np.flatnonzero(winner != pred[:, 2])
    sample = {(r, c) for r in switches for c in (winner[r], pred[r, 2])}
    sample.update((r, r % shape[1]) for r in np.linspace(0, len(qs)-1, 10, dtype=int))
    maxerr = 0.0
    for r, c in sorted(sample):
        loc = ids[r, c]
        vertices = x[cuts[c] + loc[loc >= 0]]
        ref, y = project(vertices, qs[r])
        err = np.max(np.abs(ref - scores[r, c]))
        if len(vertices) == 4:
            val = evaluate(qs[r], *vertices[:3], y, vertices[3])
            err = max(err, abs(val[-1] - line[r, c]), abs(val[0] - kappa[r, c]))
        maxerr = max(maxerr, err)
    if not maxerr <= ATOL:
        raise ValueError((name, "independent check", maxerr))

    with np.load(inputs / name, allow_pickle=False) as raw:
        gold = raw["gold"]
        if hashlib.sha256(gold.tobytes()).hexdigest() != h["gold"]:
            raise ValueError((name, "reference labels"))
    print(name, "cells", kappa.size, "switches", len(switches),
          "degenerate", int(((rank >= 0) & (rank < 2)).sum()), "zero", int(zero.sum()),
          "checked by active subsets", len(sample), "max error", maxerr, flush=True)
    return dict(kappa=kappa, rank=rank.astype(int), zero=zero.astype(bool),
                T=scores[:, :, 0], H=scores[:, :, 2], line=line,
                pred=pred, winner=winner, gold=gold)



def generate(dest, loader):
    dest.mkdir(parents=True, exist_ok=False)
    cells = dest / "cells"
    cells.mkdir()
    bins, changes = [], []
    for h in panels():
        data = loader(h)
        b, row = export(h["task"], h["budget"], data, cells)
        bins.extend(b)
        changes.append(row)
    write(dest / "bins.csv", bins)
    write(dest / "switches.csv", changes)
    write(dest / "summary.csv", summaries(bins))
    replay(dest, cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path, help="Authorized local NPZ directory")
    parser.add_argument("--rows", type=Path, help="Optional frozen four-point rows directory")
    parser.add_argument("--out", type=Path, required=True, help="New directory for anonymized results")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        generate(args.out, lambda h: compute(h, args.inputs, args.rows))
