"""Synthetic checks for fixed fourth vertices and aggregate replay."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from four.validate_geom import project
from fourangle19.geometry import evaluate
from fourangle19.replay import ATOL, bands, summarize


class FixedFourth(unittest.TestCase):
    def check(self, x, q):
        x, q = np.asarray(x, dtype=float), np.asarray(q, dtype=float)
        scores, r = project(x, q)
        k, rank, zero, t, line = evaluate(q, *x[:3], r, x[3])
        self.assertAlmostEqual(t, scores[0], delta=ATOL)
        gain = t - scores[2]
        retained = t - line
        self.assertLessEqual(k * gain, retained + ATOL)
        self.assertLessEqual(retained, gain + ATOL)
        # A separate SVD projection checks the dimension and angle.
        M = (x[1:3] - x[0]).T
        d = x[3] - r
        coef, _, expected_rank, _ = np.linalg.lstsq(M, d, rcond=None)
        self.assertEqual(rank, expected_rank)
        if not zero:
            normal = d - M @ coef
            self.assertAlmostEqual(k, (normal @ normal) / (d @ d), delta=ATOL)
        return k, rank, zero, gain, retained

    def test_exact_lower_bound_inside(self):
        # r=0, d=(1,0,1), q lies in the tetrahedron, t_line=1/8.
        x = [[-2, -2, 0], [2, -2, 0], [0, 2, 0], [1, 0, 1]]
        k, _, _, gain, retained = self.check(x, [0, 0, 0.25])
        np.testing.assert_allclose([k, gain, retained], [0.5, 1/16, 1/32], atol=1e-14)

    def test_coplanar_extension_can_have_strict_slack(self):
        x = [[0, 0], [1, 0], [0, 1], [1, 1]]
        k, _, _, gain, retained = self.check(x, [1, 1])
        self.assertEqual(k, 0.0)
        self.assertAlmostEqual(retained, gain)
        self.assertGreater(retained, 0)

    def test_repeated_triangle_vertex_and_collinearity(self):
        x = [[0, 0], [0, 0], [1, 0], [1, 1]]
        k, rank, _, _, _ = self.check(x, [0.5, 0.25])
        self.assertEqual(rank, 1)
        self.assertAlmostEqual(k, 0.8)

    def test_singleton_triangle(self):
        x = [[1, 0]] * 3 + [[0, 1]]
        k, rank, _, gain, retained = self.check(x, [0, 1])
        self.assertEqual(rank, 0)
        self.assertEqual(k, 1.0)
        self.assertAlmostEqual(gain, retained)

    def test_zero_direction(self):
        x = [[0, 0], [1, 0], [0, 1], [0, 0]]
        self.assertEqual(self.check(x, [-1, -1]), (0.0, 2, True, 0.0, 0.0))

    def test_zero_gain_with_nonzero_direction(self):
        x = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.25, 0.25, 1]]
        k, _, zero, gain, retained = self.check(x, [0.25, 0.25, -1])
        self.assertFalse(zero)
        np.testing.assert_allclose([k, gain, retained], [1, 0, 0], atol=1e-14)

    def test_mixed_boundary_and_interior(self):
        rng = np.random.default_rng(31)
        for dim in (3, 8):
            for _ in range(50):
                self.check(rng.normal(size=(4, dim)), rng.normal(size=dim))

    def test_threshold_and_violations(self):
        k = np.array([0.3, 0.5, 0.5, 1.0, 0.5])
        g = np.array([ATOL, 1.0, 1.0, 1.0, 1.0])
        l = np.array([0.0, 0.5, 0.7, 1.1, 0.2])
        table = bands("test", "full", k, g, l)
        row = summarize("test", "full", 6, table)
        self.assertEqual(row["available"], 5)
        self.assertEqual(row["positive"], 4)
        self.assertEqual(row["lower_viol"], 1)
        self.assertEqual(row["upper_viol"], 1)
        self.assertEqual(row["tight"], 1)
        self.assertAlmostEqual(row["mean_retention"], 0.625)


if __name__ == "__main__":
    unittest.main()
