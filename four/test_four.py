"""Small coordinate-based checks. Requires no corpus, GPU or external API."""

import unittest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regenerate import cell, face, weights, segment, classify, prep, np
from validate_geom import project, fourth_gap


class FourPoints(unittest.TestCase):
    def evaluate(self, x, q, expected=None):
        # Fix ABC to the first three rows, so the row-order tie test is exact.
        x = np.ascontiguousarray(x, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        q = q / np.linalg.norm(q)
        d = 2.0 - 2.0 * (x @ q)
        L = np.maximum(0.0, 2.0 - 2.0 * (x @ x.T))
        np.fill_diagonal(L, 0.0)
        T = face(d, L, 0, 1, 2, x, q)
        l, B, H = cell(d, L, x, q, 0, 1, 2, T, 2)
        ids = [0, 1, 2] if l < 0 else [0, 1, 2, l]
        ref, y = project(x[ids], q)
        np.testing.assert_allclose([T, B, H], ref, rtol=0.0, atol=2e-12)
        gap, cost = fourth_gap(x, q, ids, y)
        self.assertLessEqual(gap, 2e-12)
        if expected is not None:
            np.testing.assert_allclose([T, B, H], expected, rtol=0.0, atol=2e-12)
        if l >= 0:
            u, v = weights(d, L, x, q, 0, 1, 2)
            p = 1.0 - u - v
            ell = (
                p * L[0, l]
                + u * L[1, l]
                + v * L[2, l]
                - (p * u * L[0, 1] + p * v * L[0, 2] + u * v * L[1, 2])
            )
            line = segment(T, d[l], ell)[0]
            self.assertAlmostEqual(cost, line, delta=2e-12)
            self.assertLessEqual(H, line + 2e-12)
            self.assertLessEqual(line, T + 2e-12)
        self.assertEqual(cell(d, L, x, q, 0, 1, 2, T, 0), (-1, T, T))
        self.assertEqual(cell(d, L, x, q, 0, 1, 2, T, 1), (l, B, B))
        return l, B, H, cost

    def test_strict_interior(self):
        self.evaluate(np.eye(4), np.ones(4), [1 / 3, 1 / 3, 1 / 4])

    def test_boundary_replaces_a_vertex(self):
        q = np.array([1.0, 1.0, -1.0, 1.0])
        _, B, H, _ = self.evaluate(np.eye(4), q)
        self.assertEqual(B, H)
        self.assertAlmostEqual(B, 1 / 3)

    def test_vertex(self):
        self.evaluate(np.eye(4), [0.0, 0.0, 0.0, 1.0], [4 / 3, 0, 0])

    def test_coplanar(self):
        x = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]])
        self.evaluate(x, [0, 0, 1], [1, 1, 1])

    def test_thin_full_rank(self):
        # q projects to the origin inside the thin tetrahedron.
        eps = 1e-4
        c = np.sqrt(1 - eps**2)
        x = np.array(
            [[c, 0, eps, 0], [-c, 0, eps, 0], [0, c, -eps, 0], [0, -c, -eps, 0]]
        )
        _, B, H, _ = self.evaluate(x, [0, 0, 0, 1])
        self.assertGreater(B, H)
        self.assertAlmostEqual(H, 1.0)

    def test_tied_endpoints(self):
        x = np.vstack([np.eye(4), np.eye(4)[3]])
        self.assertEqual(self.evaluate(x, np.ones(4))[0], 3)

    def test_duplicate_abc(self):
        x = np.eye(3)[[0, 0, 1, 2]]
        self.evaluate(x, np.ones(3))

    def test_no_fourth(self):
        self.assertEqual(self.evaluate(np.eye(3), np.ones(3))[0], -1)

    def test_reweighting_can_help_distance(self):
        _, _, H, line = self.evaluate(np.eye(4), [0.65, 0.46, 0.32, 0.52])
        self.assertGreater(line, H + 1e-8)

    def test_first_class_wins_ties(self):
        x = np.vstack([np.eye(4), np.eye(4)])
        q = np.ones(4) / 2
        cuts = np.array([0, 4, 8], dtype=np.int64)
        off, L = prep(x, cuts)
        for mode in (0, 1, 2):
            self.assertEqual(classify(2.0 - 2.0 * (x @ q), off, L, x, q, cuts, mode), 0)


if __name__ == "__main__":
    unittest.main()
