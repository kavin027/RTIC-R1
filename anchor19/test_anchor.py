"""Independent projection, equality, degeneracy and audit tests on synthetic arrays."""

from itertools import combinations
import unittest

import numpy as np

from aggregate import summarize
from geometry import evaluate, optimal_angle


def normalized(z):
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


def direct(points, q):
    """Enumerate active sets. Solve affine projections using SVD in coordinates."""
    best = np.inf
    for size in range(1, len(points) + 1):
        for subset in combinations(points, size):
            origin = subset[0]
            if size == 1:
                residual = q - origin
            else:
                basis = (np.array(subset[1:]) - origin).T
                w = np.linalg.lstsq(basis, q - origin, rcond=None)[0]
                if min(w) < 0 or w.sum() > 1:
                    continue
                residual = q - origin - basis @ w
            score = residual @ residual
            if score < best:
                best = score
                projection = q - residual
    return best, projection


def oracle(x, q):
    """Reference for non-tied inputs with at least three registered points."""
    nearest = np.sum((q - x) ** 2, axis=1)
    a = nearest.argmin()
    others = [i for i in range(len(x)) if i != a]
    b = min(others, key=lambda j: direct(x[[a, j]], q)[0])
    edge, y = direct(x[[a, b]], q)
    unused = [i for i in others if i != b]
    v = min(unused, key=lambda j: direct([y, x[j]], q)[0])
    selected = direct(x[[a, b, v]], q)[0]
    complete = min(direct(x[[a, b, j]], q)[0] for j in unused)
    anchored, j, k = min((direct(x[[a, j, k]], q)[0], j, k)
                         for j, k in combinations(others, 2))
    u, v = normalized(x[[j, k]] - x[a])
    return nearest[a], edge, selected, complete, anchored, (1 + u @ v) / 2


class AnchorAudit(unittest.TestCase):
    def test_coordinate_oracle(self):
        rng = np.random.default_rng(31)
        x = normalized(rng.normal(size=(13, 5)))
        questions = normalized(rng.normal(size=(23, 5)))
        cuts = [0, 5, 13]
        scores = evaluate(x, questions, cuts)
        for i, q in enumerate(questions):
            for c, (l, h) in enumerate(zip(cuts, cuts[1:])):
                ref = oracle(x[l:h], q)
                np.testing.assert_allclose(scores[i, c, :5], ref[:5], atol=2e-12, rtol=0)
                if ref[1] - ref[4] > 1e-10:
                    self.assertAlmostEqual(scores[i, c, 5], ref[5], places=12)

    def test_sharpness(self):
        # The two edge choices tie, and the optimal triangle projects to (1-h,0,0).
        # Perturb the query along the second axis to get a unique segment winner.
        for k in (0.02, 0.25, 0.5, 0.8, 0.99):
            h = k / 2
            y = 2 * np.sqrt(k * (1 - k))
            x = np.array([[1, 0, 0], [1 - 2*k, y, 0], [1 - 2*k, -y, 0]])
            q = np.array([[1-h, t, np.sqrt(2*h-h*h-t*t)] for t in (0, 1e-7, 1e-5)])
            scores = evaluate(x, q, [0, 3])[:, 0]
            n, e, t, c, a, angle = scores.T
            self.assertAlmostEqual(n[0] - a[0], h*h, places=13)
            self.assertAlmostEqual(n[0] - e[0], k*h*h, places=13)
            np.testing.assert_allclose(angle, k, atol=1e-13)
            np.testing.assert_allclose([t, c], [a, a], atol=1e-13)
            retention = (n - e) / (n - a)
            self.assertTrue(retention[2] > retention[1] > k)

    def test_short_and_duplicate_classes(self):
        x = np.eye(3)[[0, 0, 1, 0, 0, 0, 0, 0, 1]]
        q = normalized(np.array([[1., 0., 0.], [2., 1., 1.]]))
        s = evaluate(x, q, [0, 1, 3, 6, 9])
        self.assertTrue(np.isnan(s[:, :3, 5]).all())
        np.testing.assert_allclose(s[:, :, 1:5], np.repeat(s[:, :, 1:2], 4, axis=2))
        self.assertEqual(s[0, :, :5].max(), 0.0)
        self.assertEqual(optimal_angle(np.array([[0., 0.], [1., 0.], [-1., 0.]]),
                                       0, 1, 2), 0.0)

    def test_guarded_face(self):
        # Tiny but nondegenerate triangle on the sphere.
        x = normalized(np.array([[1., 0., 0.], [1., 2e-4, 0.], [1., 0., 2e-4]]))
        q = normalized(np.array([[1., 5e-5, 7e-5]]))
        values = evaluate(x, q, [0, 3])[0, 0]
        self.assertLess(values[4], values[1] - 1e-10)
        self.assertAlmostEqual(values[4], direct(x, q[0])[0], places=14)

    def test_bad_input(self):
        for x, cuts in ((np.eye(3), [0, 1, 1, 3]), (2*np.eye(3), [0, 3])):
            with self.assertRaises(ValueError):
                evaluate(x, np.eye(3), cuts)

    def test_violations_remain_visible(self):
        data = np.array([[.1, .2, .3, .4, .75], [.1, .09, .2, .2, .5],
                         [.1, .2, .19, .3, .25], [.1, .2, .3, .2, .25],
                         [0., 0., 0., 0., np.nan]])
        row, _ = summarize(("toy", "full"), data)
        self.assertEqual(row["violations"], 4)
        self.assertEqual(row["active"], 4)
        data[0, 4] = np.nan
        with self.assertRaises(ValueError):
            summarize(("toy", "full"), data)


if __name__ == "__main__":
    unittest.main()
