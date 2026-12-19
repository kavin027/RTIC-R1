"""Independent coordinate checks of the crossed readouts and tie rules."""
from itertools import combinations
import unittest
import numpy as np

from score import batch, evaluate
from tiebreak import one_class


def project(points, q):
    """Affine least squares on all nonempty supports of size at most three."""
    best = np.inf
    for width in range(1, len(points) + 1):
        for active in combinations(points, width):
            p = active[0]
            if width > 1:
                basis = (np.asarray(active[1:]) - p).T
                weights = np.linalg.lstsq(basis, q-p, rcond=None)[0]
                if np.any(weights < 0) or weights.sum() > 1:
                    continue
                p = p + basis @ weights
            d = np.sum((q-p)**2)
            if d < best:
                best, y = d, p
    return best, y


def reference(x, q):
    a = np.sum((x-q)**2, axis=1).argmin()
    pool = [i for i in range(len(x)) if i != a]
    b = min(pool, key=lambda i: project(x[[a, i]], q)[0])
    pool.remove(b)
    first, y = project(x[[a, b]], q)
    triples = {}
    for i in pool:
        e = min(first, project(x[[a, i]], q)[0], project(x[[b, i]], q)[0])
        s = project([y, x[i]], q)[0]
        t = project(x[[a, b, i]], q)[0]
        triples[i] = (e, s, t)
    ids = [min(pool, key=lambda i: triples[i][j]) for j in range(3)]
    ids.append(min(pool[::-1], key=lambda i: triples[i][0]))
    secondary = min(pool, key=lambda i: triples[i][:2])
    return [a, b, *ids], np.array([triples[i] for i in ids]).ravel(), secondary, triples[secondary][2]


def run_class(x, q):
    L = np.maximum(0., 2. - 2. * (x @ x.T))
    np.fill_diagonal(L, 0.)
    d = 2. - 2. * (q @ x.T)
    scores, chosen, counts, flat, small, guard = batch(d, L, x, q)
    tie_scores, y = one_class(d, L, x, q, chosen)
    np.testing.assert_array_equal(tie_scores[:, 0], scores[:, 0])
    return scores, chosen, counts, flat, guard, tie_scores[:, 1], y


class CrossTests(unittest.TestCase):
    def test_direct_projection(self):
        rng = np.random.default_rng(16)
        x, q = [rng.normal(size=(m, 12)) for m in (9, 50)]
        for v in (x, q):
            v /= np.linalg.norm(v, axis=1, keepdims=True)
        score, chosen, _, _, _, yt, y = run_class(x, q)
        for r, query in enumerate(q):
            ids, oracle, last, fill = reference(x, query)
            np.testing.assert_array_equal(ids, chosen[r])
            np.testing.assert_allclose(score[r], oracle, atol=1e-12, rtol=0)
            self.assertEqual(y[r], last)
            self.assertAlmostEqual(yt[r], fill, places=12)
        self.assertTrue(np.any((y != chosen[:, 2]) & (y != chosen[:, 5])))

    def test_all_tied(self):
        x = np.eye(7)
        _, chosen, counts, flat, _, _, y = run_class(x, x[:1])
        np.testing.assert_array_equal(chosen[0], [0, 1, 2, 2, 2, 6])
        self.assertEqual(y[0], 2)
        np.testing.assert_array_equal(counts[0], [5, 5, 5])
        self.assertTrue(flat.all())

    def test_tiny_triangle(self):
        r = 1e-4
        angle = np.arange(3) * 2*np.pi/3
        x = np.column_stack((r*np.cos(angle), r*np.sin(angle), np.full(3, np.sqrt(1.-r*r))))
        q = np.array([[0., 0., 1.]])
        score, _, _, _, guard, yt, _ = run_class(x, q)
        self.assertEqual(guard[0], 1)
        self.assertTrue(np.all(score[0, 2::3] < 1e-15))
        self.assertGreater(score[0, 0], 2e-9)
        self.assertLess(yt[0], 1e-15)

    def test_short_and_duplicate_classes(self):
        x = np.array([[1., 0.]] * 6)
        out = evaluate(x, x[:1], np.array([0, 1, 3, 6]))
        self.assertTrue(out["class_ties"].all())
        self.assertTrue((out["pred"] == 0).all())
        self.assertTrue((out["chosen"][:, :2, 2:] == -1).all())
        self.assertEqual(out["guards"].sum(), 1)


if __name__ == "__main__":
    unittest.main()
