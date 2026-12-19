"""Numerical regressions for public decisions and fixed-pair completion.

The synthetic examples have analytic solutions and require only NumPy.
"""
import unittest

import numpy as np

from cross.public.readouts import guarded
from revision.public.kernels import prep, route, scan, sixcells
from round2.completion import benchmark
from rtic import RTIC


def packed(model):
    rows = [x for x, _ in model._data.values()]
    cuts = np.cumsum([0] + [len(x) for x in rows], dtype=np.int64)
    x = np.vstack(rows)
    off, pairs = prep(x, cuts)
    return x, cuts, off, pairs


def small_triangle(radius=1.e-4):
    q = np.array([0., 0., 1.])
    theta = np.arange(3) * 2 * np.pi / 3
    a = np.c_[radius*np.cos(theta), radius*np.sin(theta),
              np.full(3, np.sqrt(1.-radius**2))]
    z = 3.e-5
    b = np.tile([z, 0., np.sqrt(1.-z*z)], (3, 1))
    b[1:, 0] += .003
    b[1:, 1] = [.003, -.003]
    return RTIC({"A": a, "B": b}), q


class TestCertificate(unittest.TestCase):
    def check_routes(self, model, q, label):
        x, cuts, off, pairs = packed(model)
        decision = model.classify(q)
        proposed, passed, gap = model.certificate(q)
        self.assertEqual(decision.label, label)
        self.assertEqual(proposed, label)
        self.assertEqual(passed, gap > benchmark.MARGIN)
        self.assertEqual(model.compare(q)["RT"], decision.scores)
        for method in (0, 1, 2):
            pred, _, margin = benchmark.serve(method, x, q, cuts, off, pairs)
            self.assertEqual(list(model._data)[pred], label)
            if method == 1:
                self.assertEqual(margin > benchmark.MARGIN, passed)
        return decision, passed

    def test_small_face_counterexample(self):
        # The old absolute determinant cutoff replaced the interior by
        # three edges, declared B with margin 1.6e-9, while direct C chose A.
        model, q = small_triangle()
        x, cuts, _, _ = packed(model)
        a_upper = np.sum((x[:3].mean(axis=0)-q)**2)
        b_lower = x[3:, 0].min()**2
        self.assertLess(a_upper, b_lower)
        decision, passed = self.check_routes(model, q, "A")
        self.assertTrue(passed)
        self.assertAlmostEqual(decision.scores["A"], a_upper, delta=1.e-22)
        self.assertGreaterEqual(decision.scores["B"], b_lower-1.e-15)
        scores = sixcells(x, q[None, :], cuts)
        np.testing.assert_allclose(scores[0, 0, [2, 5]], a_upper, atol=1.e-22, rtol=0.)
        self.assertGreater(scores[0, 0, 3], b_lower)

    def test_missing_coordinates_abstains_on_either_side(self):
        model, q = small_triangle(5.e-4)
        x, cuts, off, pairs = packed(model)
        d = 2.-2.*(x@q)
        # A distance-only caller cannot check a fragile selected face.
        self.assertTrue(np.isposinf(scan(d[:3], pairs[:9].reshape(3, 3), 2, 3, True)[3]))
        self.assertTrue(np.isneginf(route(d, cuts, off, pairs, 2)[1]))
        # Make that same uncertain face a rival by adding a perfect match.
        model.add("exact", [q])
        x, cuts, off, pairs = packed(model)
        win, gap = route(2.-2.*(x@q), cuts, off, pairs, 2)
        self.assertEqual(win, 2)
        self.assertTrue(np.isneginf(gap))
        self.check_routes(model, q, "exact")

    def test_near_collinear_and_duplicate_rows(self):
        # The nearest point is (z,0,0) for every opening angle, so the
        # squared distance to the filled face is exactly 1-z^2. The rival
        # wins by 5e-10. A reduced plane score lost over 1e-9 on thin faces
        # just outside the coordinate guard on a binary64 implementation.
        z = .01
        q = np.array([z, 0., np.sqrt(1.-z*z)])
        target = 1.-z*z
        cosine = 1.-.5*(target-5.e-10)
        rival = cosine*q + np.array([0., np.sqrt(1.-cosine*cosine), 0.])
        for angle in (0., 1.e-9, 1.e-5, 2.0277305773057732e-4, .001, .01):
            with self.subTest(angle=angle):
                a = np.array([[1., 0., 0.],
                              [-np.cos(angle), np.sin(angle), 0.],
                              [-np.cos(angle), -np.sin(angle), 0.]])
                model = RTIC({"A": a, "B": [rival]*3})
                _, L = model._data["A"]
                self.assertEqual(guarded(L[0,1], L[0,2], L[1,2]), angle < 2.e-4)
                decision, passed = self.check_routes(model, q, "B")
                self.assertTrue(passed)
                self.assertAlmostEqual(decision.scores["A"], target, delta=1.e-13)

    def test_guarded_omitted_candidate_preserves_full_bound(self):
        # The duplicate is omitted by the sequential selector. Its uncertain
        # bound must still protect against every possible improvement.
        q = np.ones(3)/np.sqrt(3.)
        model = RTIC({"A": np.vstack((np.eye(3), [1., 0., 0.])), "B": [q, q]})
        decision, passed = self.check_routes(model, q, "B")
        self.assertFalse(passed)
        self.assertEqual(decision.vertices["A"], (0, 1, 2))
        x, cuts, off, pairs = packed(model)
        _, extra, gap = benchmark.serve(1, x, q, cuts, off, pairs)
        self.assertLessEqual(gap, benchmark.MARGIN)
        self.assertGreater(extra, 0)

    def test_scale_sweep(self):
        for radius in (1.e-8, 1.e-6, 1.e-5, 1.e-4, 5.e-4, 7.e-4, 1.e-3):
            with self.subTest(radius=radius):
                model, q = small_triangle(radius)
                decision, _ = self.check_routes(model, q, "A")
                expected = (1.-np.sqrt(1.-radius**2))**2
                self.assertAlmostEqual(decision.scores["A"], expected, delta=1.e-15)


if __name__ == "__main__":
    unittest.main()
