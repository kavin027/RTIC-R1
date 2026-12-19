"""Private-input runner for the matched MTR-CES four-point experiment.

Frozen embeddings are supplied by the caller. Never distribute the resulting
local support indices, per-class scores or per-request output without permission.
The optional timing covers T3, B4 and H4 only. The auxiliary segment readout
starts at the joint ABC projection, unlike a four-step sequential path.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"

import numpy as np
import numba
from numba import njit
from threadpoolctl import threadpool_info, threadpool_limits

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE / "revision/public"))
from kernels import prep
from readouts import segment, face, guarded, choose


def load(inputs, h):
    key = h["task"] + "-" + h["budget"]
    with np.load(inputs / (key + ".npz"), allow_pickle=False) as z:
        out = [np.ascontiguousarray(z[t]) for t in ("x", "q", "cuts")]
    for name, a in zip(("x", "q", "cuts"), out):
        if hashlib.sha256(a.tobytes()).hexdigest() != h[name]:
            raise ValueError(f"{key} has a different {name} array")
    x, q, cuts = out
    if np.diff(cuts).min() < 3 or cuts[0] != 0 or cuts[-1] != len(x):
        raise ValueError("These panels require at least three examples per class.")
    return x, q, cuts


@njit
def weights(d, L, x, q, i, j, k):
    """B and C weights of the joint projection onto triangle ABC."""
    A = L[i, j]
    B = L[i, k]
    C = L[j, k]
    a, t = segment(d[i], d[j], A)
    u, v = t, 0.0
    e, t = segment(d[i], d[k], B)
    if e < a:
        a, u, v = e, 0.0, t
    e, t = segment(d[j], d[k], C)
    if e < a:
        a, u, v = e, 1.0 - t, t
    if guarded(A, B, C):
        m = np.empty((len(q), 2))
        m[:, 0] = x[j] - x[i]
        m[:, 1] = x[k] - x[i]
        b = q - x[i]
        w, _, rank, _ = np.linalg.lstsq(m, b, rcond=len(q) * np.finfo(np.float64).eps)
        if rank == 2 and min(w[0], w[1], 1.0 - w[0] - w[1]) >= 0.0:
            return w[0], w[1]
    else:
        h = (A + B - C) * 0.5
        det = A * B - h * h
        f = (d[i] - d[j] + A) * 0.5
        g = (d[i] - d[k] + B) * 0.5
        s = (f * B - h * g) / det
        t = (g * A - h * f) / det
        if min(s, t, 1.0 - s - t) >= 0.0:
            return s, t
    return u, v


@njit
def fourth(d, L, x, q, i, j, k, T):
    """From the projected point, choose the best segment endpoint. The first exact tie wins."""
    u, v = weights(d, L, x, q, i, j, k)
    p = 1.0 - u - v
    cross = p * u * L[i, j] + p * v * L[i, k] + u * v * L[j, k]
    best = np.inf
    m = -1
    for h in range(len(d)):
        if h == i or h == j or h == k:
            continue
        ell = p * L[i, h] + u * L[j, h] + v * L[k, h] - cross
        z, _ = segment(T, d[h], ell)
        if z < best:
            m = h
            best = z
    return m


@njit
def solid(d, L, x, q, i, j, k, l, B4):
    """Return the smaller residual of the boundary and any strict interior fit."""
    a = L[i, j]
    b = L[i, k]
    c = L[i, l]
    e = 0.5 * (a + b - L[j, k])
    f = 0.5 * (a + c - L[j, l])
    g = 0.5 * (b + c - L[k, l])
    h = 0.5 * (d[i] - d[j] + a)
    m = 0.5 * (d[i] - d[k] + b)
    n = 0.5 * (d[i] - d[l] + c)
    A = b * c - g * g
    B = f * g - e * c
    C = e * g - b * f
    D = a * c - f * f
    E = e * f - a * g
    F = a * b - e * e
    det = a * A + e * B + f * C
    # Ill-conditioned Gram solve: use the embedding coordinates instead.
    # On rank loss, all convex combinations already lie on the four triangles.
    if (
        det <= 1.0e-8 * (a + b + c) ** 3
        or min(a, b, c, L[j, k], L[j, l], L[k, l]) <= 1.0e-12
    ):
        M = np.empty((len(q), 3))
        M[:, 0] = x[j] - x[i]
        M[:, 1] = x[k] - x[i]
        M[:, 2] = x[l] - x[i]
        r = q - x[i]
        w, _, rank, _ = np.linalg.lstsq(M, r, rcond=len(q) * np.finfo(np.float64).eps)
        if rank == 3 and min(w[0], w[1], w[2], 1.0 - w.sum()) > 0.0:
            r -= M @ w
            return min(B4, r @ r)
        return B4
    u = (A * h + B * m + C * n) / det
    v = (B * h + D * m + E * n) / det
    w = (C * h + E * m + F * n) / det
    z = 1.0 - u - v - w
    if min(u, v, w, z) > 0.0:
        # Evaluate a feasible convex combination.
        H = (
            z * d[i]
            + u * d[j]
            + v * d[k]
            + w * d[l]
            - z * (u * a + v * b + w * c)
            - u * (v * L[j, k] + w * L[j, l])
            - v * w * L[k, l]
        )
        return min(H, B4)
    return B4


@njit
def cell(d, L, x, q, i, j, k, T, mode):
    """Use mode 0 for T3, 1 for B4 and 2 for H4. Return -1 if no fourth vertex."""
    if mode == 0 or len(d) <= 3:
        return -1, T, T
    l = fourth(d, L, x, q, i, j, k, T)
    b = min(
        T,
        face(d, L, i, j, l, x, q),
        face(d, L, i, k, l, x, q),
        face(d, L, j, k, l, x, q),
    )
    if mode == 1:
        return l, b, b
    return l, b, solid(d, L, x, q, i, j, k, l, b)


@njit
def classify(d, off, L, x, q, cuts, mode):
    """One warmed, single-query selection and prediction pass."""
    low = np.inf
    winner = -1
    for c in range(len(cuts) - 1):
        a, b = cuts[c], cuts[c + 1]
        n = b - a
        Z = L[off[c] : off[c + 1]].reshape(n, n)
        dx = d[a:b]
        X = x[a:b]
        T, i, j, k = choose(dx, Z, 4, 6, X, q)
        l, B, H = cell(dx, Z, X, q, i, j, k, T, mode)
        if H < low:
            low = H
            winner = c
    return winner


@njit
def audit(ds, L, x, qs, v, s):
    """Store the same ordered vertices for every readout, then score each class."""
    for r in range(len(qs)):
        d = ds[r]
        q = qs[r]
        T, i, j, k = choose(d, L, 4, 6, x, q)
        l, B, H = cell(d, L, x, q, i, j, k, T, 2)
        v[r, 0], v[r, 1], v[r, 2], v[r, 3] = i, j, k, l
        s[r, 0], s[r, 1], s[r, 2] = T, B, H


@njit
def segment_replay(d, off, L, x, q, cuts, V):
    """Fit only the fourth share, using the same support as B4 and H4."""
    out = np.empty(len(cuts) - 1)
    mismatch = 0
    dmismatch = 0
    for r in range(len(cuts) - 1):
        a, b = cuts[r], cuts[r + 1]
        n = b - a
        Z = L[off[r] : off[r + 1]].reshape(n, n)
        dx = d[a:b]
        X = x[a:b]
        T, i, j, k = choose(dx, Z, 4, 6, X, q)
        l = fourth(dx, Z, X, q, i, j, k, T) if n > 3 else -1
        if i != V[r, 0] or j != V[r, 1] or k != V[r, 2]:
            mismatch += 1
        if l != V[r, 3]:
            dmismatch += 1
        i, j, k, l = V[r, 0], V[r, 1], V[r, 2], V[r, 3]
        T = min(segment(dx[i], dx[j], Z[i, j])[0], face(dx, Z, i, j, k, X, q))
        out[r] = T
        if l >= 0:
            u, v = weights(dx, Z, X, q, i, j, k)
            p = 1.0 - u - v
            D = (
                p * Z[i, l]
                + u * Z[j, l]
                + v * Z[k, l]
                - (p * u * Z[i, j] + p * v * Z[i, k] + u * v * Z[j, k])
            )
            out[r] = segment(T, dx[l], D)[0]
    return out, mismatch, dmismatch


def precompute(h, args):
    key = h["task"] + "-" + h["budget"]
    dest = args.out / "rows" / (key + ".npz")
    x, q, cuts = load(args.inputs, h)
    off, L = prep(x, cuts)
    s = np.empty((len(q), len(cuts) - 1, 3))
    v = np.empty((len(q), len(cuts) - 1, 4), dtype="i4")
    for c, (a, b) in enumerate(zip(cuts, cuts[1:])):
        n = b - a
        audit(
            np.ascontiguousarray(2.0 - 2.0 * (q @ x[a:b].T)),
            L[off[c] : off[c + 1]].reshape(n, n),
            x[a:b],
            q,
            v[:, c],
            s[:, c],
        )
    assert np.isfinite(s).all() and s.min() > -1e-9 and np.all(np.diff(s, axis=2) <= 0)
    pred = s.argmin(axis=1)
    if args.binding:
        with np.load(args.binding / (key + ".npz"), allow_pickle=False) as z:
            np.testing.assert_array_equal(
                v[:, :, :3], z["support"][:, 1].transpose(1, 0, 2)
            )
            np.testing.assert_array_equal(pred[:, 0], z["base"][3])
    for c, n in enumerate(np.diff(cuts)):
        assert (
            (v[:, c, : min(n, 4)] >= 0).all()
            and v[:, c].max() < n
            and (np.diff(np.sort(v[:, c], axis=1), axis=1) > 0).all()
        )
    # Auxiliary single-query replay holds the batch support fixed, even
    # when dot-product rounding changes the selection among tied examples.
    line = np.empty_like(s[:, :, 0])
    first = last = 0
    for r, u in enumerate(q):
        line[r], m, dm = segment_replay(2.0 - 2.0 * (x @ u), off, L, x, u, cuts, v[r])
        first += m
        last += dm
    assert np.all(line >= s[:, :, 2] - 1e-10) and np.all(line <= s[:, :, 0] + 1e-10)
    line_pred = line.argmin(axis=1)
    # Read reference labels only after the supports and decisions are final.
    with np.load(args.inputs / (key + ".npz"), allow_pickle=False) as raw:
        gold = raw["gold"]
        if hashlib.sha256(gold.tobytes()).hexdigest() != h["gold"]:
            raise ValueError(f"{key} has a different reference label array")
    print(
        key,
        "single vs batch support differences ABC, D",
        first,
        last,
        "correct T3/B4/H4/line",
        *(pred == gold[:, None]).sum(0),
        int((line_pred == gold).sum()),
    )
    np.savez_compressed(dest, v=v, s=s, pred=pred, line=line, line_pred=line_pred)
    print("saved", key, v.shape, flush=True)


def serve(method, x, q, cuts, off, L):
    return classify(2.0 - 2.0 * (x @ q), off, L, x, q, cuts, method)


def timing(h, args):
    import psutil

    key = h["task"] + "-" + h["budget"]
    dest = args.out / "times" / (key + ".npz")
    x, q, cuts = load(args.inputs, h)
    off, L = prep(x, cuts)
    with np.load(args.out / "rows" / (key + ".npz"), allow_pickle=False) as data:
        expected = data["pred"]
    t = np.zeros((len(q), 3, 3), dtype=np.int64)
    y = np.full((len(q), 3), -1, dtype="i4")
    for query in q[:3]:
        for j in range(3):
            serve(j, x, query, cuts, off, L)
    clock = time.perf_counter_ns
    for r in range(3):
        for pos in range(len(q)):
            i = len(q) - 1 - pos if r == 1 else pos
            query = q[i]
            for j in range(3):
                m = (pos + r + j) % 3
                start = clock()
                label = serve(m, x, query, cuts, off, L)
                t[i, r, m] = clock() - start
                if r:
                    assert label == y[i, m]
                y[i, m] = label
        print("timing", key, r + 1, flush=True)
    assert psutil.Process().cpu_affinity() == [args.cpu] and all(
        z["num_threads"] == 1 for z in threadpool_info()
    )
    np.testing.assert_array_equal(y, expected)
    np.savez_compressed(dest, ns=t, pred=y)


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions to run the numerical checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="Authorized task-budget NPZ directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New local directory for the private results",
    )
    parser.add_argument(
        "--binding",
        type=Path,
        help="Optional binding17/rows for exact ABC / T3 comparison",
    )
    parser.add_argument(
        "--timing", action="store_true", help="Also measure the three primary methods"
    )
    parser.add_argument("--cpu", type=int, default=6, help="Logical CPU for --timing")
    args = parser.parse_args()
    with (CODE / "revision/public/inputs.csv").open(encoding="ascii", newline="") as f:
        panels = list(csv.DictReader(f))
    if args.timing:
        import psutil

        psutil.Process().cpu_affinity([args.cpu])
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "rows").mkdir()
    with threadpool_limits(limits=1):
        for h in panels:
            precompute(h, args)
        if args.timing:
            (args.out / "times").mkdir()
            for h in panels:
                timing(h, args)
            # Avoid recording paths or usernames in the host metadata.
            libs = [
                {k: v for k, v in b.items() if k != "filepath"}
                for b in threadpool_info()
            ]
            env = dict(
                processor=platform.processor(),
                cpu=args.cpu,
                python=platform.python_version(),
                numpy=np.__version__,
                numba=numba.__version__,
                blas=libs,
            )
            (args.out / "machine.json").write_text(
                json.dumps(env, indent=2), encoding="utf8"
            )


if __name__ == "__main__":
    main()
