"""Cross fixed-pair selectors and readouts on the 14 hash-checked registries."""
import argparse
from pathlib import Path
import sys

import numpy as np
from numba import njit

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from anchor19.geometry import load, panels
from cross.public.readouts import choose, face, guarded, segment

CELLS = tuple(i + j for i in "ESTX" for j in "EST")


@njit
def fits(d, lengths, x, q, a, b, v, edge, t):
    """Keep CES arithmetic on [y,v]. T includes the available edges."""
    u, m, w = lengths[a, b], lengths[a, v], lengths[b, v]
    av = segment(d[a], d[v], m)[0]
    bv = segment(d[b], d[v], w)[0]
    e = min(edge, av, bv)
    # Since b minimizes the first-edge score, [a,v] cannot improve it.
    if av < edge:
        raise ArithmeticError("First edge was not minimal")
    ell = (1 - t) * m + t * w - t * (1 - t) * u
    s = segment(edge, d[v], ell)[0]
    f = min(e, face(d, lengths, a, b, v, x, q))
    if f > s + 1e-10 or s > edge + 1e-10:
        raise ArithmeticError("Containment error")
    return e, s, f


@njit
def batch(distances, lengths, x, queries):
    n, m = distances.shape
    score = np.empty((n, 4, 3))
    # a, b, E, S, T, X positions. X is reverse E tie breaking.
    idx = np.full((n, 6), -1, np.int32)
    ties = np.zeros((n, 3), np.int32)
    no_gain = np.zeros((n, 3), np.bool_)
    small = np.zeros((n, 3), np.bool_)
    guards = np.zeros(n, np.int32)
    for r in range(n):
        d = distances[r]
        old, a, b, ces = choose(d, lengths, 4, 6, x, queries[r])
        idx[r, 0], idx[r, 1] = a, b
        if m < 3:
            score[r, :, :] = old
            continue
        edge, t = segment(d[a], d[b], lengths[a, b])
        best = np.full(3, np.inf)
        for v in range(m):
            if v == a or v == b:
                continue
            guards[r] += guarded(lengths[a, b], lengths[a, v], lengths[b, v])
            z = fits(d, lengths, x, queries[r], a, b, v, edge, t)
            for j in range(3):
                if z[j] < best[j]:
                    best[j] = z[j]
                    ties[r, j] = 1
                    idx[r, 2+j] = v
                    for k in range(3):
                        score[r, j, k] = z[k]
                elif z[j] == best[j]:
                    ties[r, j] += 1
            if z[0] == best[0]:
                idx[r, 5] = v
                for k in range(3):
                    score[r, 3, k] = z[k]
        if idx[r, 3] != ces or abs(old - score[r, 1, 2]) > 1e-10:
            raise ArithmeticError("Unrestricted CES mismatch")
        for j in range(3):
            no_gain[r, j] = best[j] >= edge
            small[r, j] = edge - best[j] <= 1e-12
            for k in range(4):
                if score[r, k, j] < best[j]:
                    raise ArithmeticError("Selector mismatch")
    return score.reshape((n, 12)), idx, ties, no_gain, small, guards


def evaluate(x, q, cuts):
    """Return anonymous local positions and decisions. No gold labels needed."""
    x, q = (np.ascontiguousarray(v, dtype=np.float64) for v in (x, q))
    sizes = np.diff(cuts)
    if (q.ndim != 2 or x.ndim != 2 or x.shape[1] != q.shape[1] or
            min(q.shape) < 1 or cuts.ndim != 1 or len(cuts) < 2 or
            cuts[0] != 0 or cuts[-1] != len(x) or min(sizes) < 1 or
            cuts.dtype.kind not in "iu" or
            any(not np.allclose(np.linalg.norm(z, axis=1), 1., atol=1e-12, rtol=0)
                for z in (x, q))):
        raise ValueError("Expected ordered binary64 unit vectors and valid class cuts")
    dim = len(q), len(sizes)
    score = np.empty((*dim, len(CELLS)))
    chosen = np.empty((*dim, 6), dtype=np.int32)
    multiplicity = np.empty((*dim, 3), dtype=np.int32)
    flat = np.empty((*dim, 3), dtype=bool)
    small = np.empty_like(flat)
    guards = np.empty(dim, dtype=np.int32)
    for c, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        v = x[lo:hi]
        L = np.maximum(0., 2. - 2. * (v @ v.T))
        np.fill_diagonal(L, 0.)
        D = np.ascontiguousarray(2. - 2. * (q @ v.T))
        (score[:, c], chosen[:, c], multiplicity[:, c], flat[:, c],
         small[:, c], guards[:, c]) = batch(D, L, v, q)
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite readouts")
    np.testing.assert_array_equal(score[:, :, 0], score[:, :, 9])
    pred = score.argmin(axis=1)
    class_ties = np.sum(score == score.min(axis=1, keepdims=True), axis=1) > 1
    return dict(pred=pred, chosen=chosen, multiplicity=multiplicity, flat=flat,
                small=small, guards=guards, class_ties=class_ties, sizes=sizes, cells=CELLS)


def check_history(path, gold, cuts, out):
    """Original third-point columns RE, RS, RF, Opt and original CES vertices."""
    with np.load(path, allow_pickle=False) as old:
        np.testing.assert_array_equal(old["gold"], gold)
        np.testing.assert_array_equal(old["cuts"], cuts)
        vertices = old["vertices"]
        np.testing.assert_array_equal(vertices[:, :, :3], out["chosen"][:, :, [0, 1, 3]])
        np.testing.assert_array_equal(old["pred"][:, [3, 4, 5, 8]], out["pred"][:, [3, 4, 5, 8]])
        return int(np.sum(vertices[:, :, 12] != out["chosen"][:, :, 4]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New directory for anonymous rows")
    parser.add_argument("--history", type=Path, help="Optional archive of original third-point NPZ files")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    for name, row in panels():
        x, q, cuts, gold = load(args.inputs / name, row)
        out = evaluate(x, q, cuts)
        if args.history:
            delta = check_history(args.history / name, gold, cuts, out)
            print("Matched four decisions and CES indices. Changed T indices", delta)
        np.savez_compressed(args.out / name, gold=gold, **out)
        print(name, len(gold), "correct", (out["pred"] == gold[:, None]).sum(0).tolist(),
              "guards", out["guards"].sum(), flush=True)


if __name__ == "__main__":
    main()
