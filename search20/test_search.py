"""Synthetic regression tests. No data files required."""

import hashlib
import sys
from io import BytesIO
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cross.public.readouts import segment
from search20.audit import audit, screen
from search20.search import distances, evaluate


def historical(x, q):
    """Legacy absolute-det branch for a single three-row class."""
    L, D = distances(x, q[None, :])
    d = D[0]
    best = min(segment(d[i], d[j], L[i, j])[0] for i, j in combinations(range(3), 2))
    u, v, w = L[0, 1], L[0, 2], L[1, 2]
    c = (u + v - w) * 0.5
    det = u * v - c * c
    if det > 1.0e-14:
        h, g = (d[0] - d[1] + u) * 0.5, (d[0] - d[2] + v) * 0.5
        a, b = (v * h - c * g) / det, (u * g - c * h) / det
        if min(a, b) >= 0.0 and a + b <= 1.0:
            best = min(best, d[0] - a * h - b * g)
    return det, best


def ring(r):
    t = 2 * np.pi * np.arange(3) / 3
    return np.column_stack((r * np.cos(t), r * np.sin(t), np.full(3, np.sqrt(1.0 - r * r))))


def test_small():
    q = np.array([0.0, 0.0, 1.0])
    r = 1.0e-4
    x = ring(r)
    y = np.tile([3.0e-5, 0.0, np.sqrt(1.0 - 9.0e-10)], (3, 1))
    det, a = historical(x, q)
    b = historical(y, q)[1]
    assert 0 < det < 1.0e-14 and a > b
    result = evaluate(np.vstack((x, y)), q[None, :], [0, 3, 6])[0]
    np.testing.assert_allclose(result[0], (1.0 - x[0, 2]) ** 2, rtol=1.0e-12, atol=0.0)
    np.testing.assert_allclose(result[1], ((q - y[0]) ** 2).sum(), rtol=1.0e-12, atol=0.0)
    assert (result.argmin(axis=0) == 0).all()
    print("small unit triangle vs repeated point", det, "old", a, b, "new", *result[:, 1])


def test_archived_repair():
    # Use in-memory fixtures to exercise the screen, the full-class rerun,
    # the digest checks and the corrected winners without external files.
    x = np.vstack((ring(1.0e-4), np.tile([3.0e-5, 0.0, np.sqrt(1.0 - 9.0e-10)], (3, 1))))
    q = np.array([[0.0, 0.0, 1.0]])
    cuts, gold = np.array([0, 3, 6]), np.array([0])
    src, history = BytesIO(), BytesIO()
    inputs = {"x": x, "q": q, "cuts": cuts, "gold": gold}
    manifest = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in inputs.items()}
    manifest["budget"] = "full"
    np.savez(src, **inputs)
    old = np.array([[historical(x[:3], q[0])[1], historical(x[3:], q[0])[1]]])
    score = np.repeat(old[:, :, None], 4, axis=2)
    digest = hashlib.sha256(score.tobytes()).hexdigest()
    np.savez(
        history,
        score=score,
        pred=score.argmin(1),
        cuts=cuts,
        gold=gold,
        candidates=np.full(4, 2),
        methods=("R1", "C", "A", "Exact"),
    )
    src.seek(0)
    src.name = "synthetic"
    history.seek(0)
    result = audit(src, history, manifest, False, digest)
    assert result["recomputed"].all()
    assert (result["old"].argmin(1) == 1).all()
    assert (result["new"].argmin(1) == 0).all()


def test_unanchored():
    # The extra nearest point forces the winning face to exclude the anchor.
    r = 1.0e-4
    q = np.array([0.0, 0.0, 1.0, 0.0])
    x = np.column_stack((ring(r), np.zeros(3)))
    v = np.vstack(([0.0, 0.0, np.sqrt(1.0 - r * r / 4), r / 2], x))
    L, D = distances(v, q[None, :])
    assert D.argmin() == 0
    stats, _ = screen(L, np.eye(4, dtype=bool), np.array([1, 0, 0, 0]))
    assert tuple(stats[:6]) == (4, 0, 4, 4, 4, 4) and tuple(stats[8:]) == (3, 4)
    anchored, full = evaluate(v, q[None, :], [0, 4])[0, 0]
    np.testing.assert_allclose(full, (1.0 - x[0, 2]) ** 2, rtol=1.0e-12, atol=0.0)
    assert anchored >= r * r / 8
    print("nearest anchor outside optimal face", anchored, full)


def svd(x, q):
    # Direct coordinate least squares on all feasible supports of size <=3.
    # A may use an edge that does not contain the anchor, assigning it zero weight.
    a = np.argmin(np.linalg.norm(q - x, axis=1))
    anchored = full = np.inf
    for size in range(1, 4):
        for ids in combinations(range(len(x)), size):
            first = x[ids[0]]
            displacement = q - first
            if size > 1:
                matrix = (x[list(ids[1:])] - first).T
                coeff = np.linalg.lstsq(matrix, displacement, rcond=None)[0]
                if coeff.min() < 0 or coeff.sum() > 1:
                    continue
                displacement = displacement - matrix @ coeff
            score = displacement @ displacement
            full = min(full, score)
            if size < 3 or a in ids:
                anchored = min(anchored, score)
    return anchored, full


def test_svd():
    rng = np.random.default_rng(20261219)

    def unit(n):
        x = rng.normal(size=(n, 5))
        return x / np.linalg.norm(x, axis=1)[:, None]

    count = 0
    for n in (1, 2, 3, 4, 8):
        x = unit(n)
        q = np.vstack((unit(6), x[:1]))
        for mode in range(3):
            if mode == 1:
                x[-1] = x[0]
            if mode == 2:
                x[:] = x[0]
            observed = evaluate(x, q, [0, n])[:, 0]
            expected = np.array([svd(x, y) for y in q])
            np.testing.assert_allclose(observed, expected, rtol=0.0, atol=1.0e-12)
            count += len(q)
    # The class order resolves score ties exactly.
    x = np.tile([1.0, 0.0], (6, 1))
    tied = evaluate(x, np.array([[0.0, 1.0]]), [0, 3, 6])
    np.testing.assert_array_equal(tied.argmin(1), [[0, 0]])
    print("coordinate least-squares checks", count, "and class ties")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    test_small()
    test_archived_repair()
    test_unanchored()
    test_svd()
