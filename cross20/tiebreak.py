"""Follow-up selector Y. Resolve E ties by S, then by registry order."""
import argparse
from pathlib import Path

import numpy as np
from numba import njit

from score import fits, load, panels, segment


@njit
def one_class(ds, L, x, queries, positions):
    vals = np.empty((len(ds), 2))
    selected = np.full(len(ds), -1, dtype=np.int32)
    for i, d in enumerate(ds):
        a, b, first_e, ces = positions[i, :4]
        if len(d) < 3:
            vals[i, :] = d[a] if b < 0 else segment(d[a], d[b], L[a, b])[0]
            continue
        edge, t = segment(d[a], d[b], L[a, b])
        best_e = best_s = np.inf
        first = -1
        ces_e = np.inf
        for v in range(len(d)):
            if v == a or v == b:
                continue
            av = segment(d[a], d[v], L[a, v])[0]
            bv = segment(d[b], d[v], L[b, v])[0]
            e = min(edge, av, bv)
            if v == ces:
                ces_e = e
            if e > best_e:
                continue
            ell = (1.-t)*L[a, v] + t*L[b, v] - t*(1.-t)*L[a, b]
            s = segment(edge, d[v], ell)[0]
            if e < best_e:
                first = v
            if e < best_e or s < best_s:
                best_e, best_s, selected[i] = e, s, v
        if first != first_e or (ces_e == best_e) != (selected[i] == ces):
            raise ArithmeticError("E minimizer or CES inclusion mismatch")
        e, s, f = fits(d, L, x, queries[i], a, b, selected[i], edge, t)
        if e != best_e or s != best_s:
            raise ArithmeticError("Tie break mismatch")
        vals[i, 0], vals[i, 1] = e, f
    return vals, selected


def score(x, q, cuts, chosen):
    x, q = [np.ascontiguousarray(v, dtype=np.float64) for v in (x, q)]
    scores = np.empty((*chosen.shape[:2], 2))
    y = np.empty(chosen.shape[:2], dtype=np.int32)
    for c, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        v = x[lo:hi]
        L = np.maximum(0., 2. - 2. * (v @ v.T))
        np.fill_diagonal(L, 0.)
        ds = np.ascontiguousarray(2. - 2. * (q @ v.T))
        scores[:, c], y[:, c] = one_class(ds, L, v, q, chosen[:, c])
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite scores")
    return scores.argmin(axis=1), y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    for name, row in panels():
        x, q, cuts, gold = load(args.inputs / name, row)
        with np.load(args.rows / name, allow_pickle=False) as z:
            np.testing.assert_array_equal(z["gold"], gold)
            np.testing.assert_array_equal(z["sizes"], np.diff(cuts))
            chosen, pred = z["chosen"], z["pred"]
        result, y = score(x, q, cuts, chosen)
        np.testing.assert_array_equal(result[:, 0], pred[:, 0])
        yt = result[:, 1]
        np.savez_compressed(args.out / name, YT=yt, Y=y)
        st, ok = pred[:, 5] == gold, yt == gold
        print(name, "YT", ok.sum(), "ST fixes, losses", (st & ~ok).sum(),
              (~st & ok).sum(), "CES E-optimal", (y == chosen[:, :, 3]).sum(), flush=True)


if __name__ == "__main__":
    main()
