"""leaforder's order is optimal: checked against brute force over every order the tree allows (small trees), and
against a separate simple dynamic program (n = 20..70). Only facts about leaforder's result are asserted."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np                                                       # noqa: E402
from scipy.cluster import hierarchy                                      # noqa: E402

import leaforder                                                         # noqa: E402
from leaforder import _dp                                                # noqa: E402
from reference import KINDS, METHODS, brute_optimum, distances, path_cost, simple_dp_optimum, square  # noqa: E402

TOL = 1e-9


def at_most(a, b):
    """a <= b up to a relative 1e-9 (exact when b is 0)."""
    return a <= b + TOL * abs(b)


class BruteForce(unittest.TestCase):
    def test_small_trees_all_kinds_all_methods(self):
        """8 input kinds x 7 linkage methods x n = 2..11 x 4 trees = 2240 trees."""
        rng = np.random.default_rng(20261213)
        checked = 0
        for kind in KINDS:
            for method in METHODS:
                for n in range(2, 12):
                    for _ in range(4):
                        y = distances(kind, n, rng)
                        Z = hierarchy.linkage(y, method=method)
                        D = square(y)
                        opt = brute_optimum(Z, D)
                        Zo = leaforder.optimal_leaf_ordering(Z, y)
                        ours = path_cost(hierarchy.leaves_list(Zo), D)
                        with self.subTest(kind=kind, method=method, n=n):
                            self.assertTrue(at_most(ours, opt), f"ours {ours!r} > optimum {opt!r}")
                            self.assertTrue(at_most(opt, ours))
                            self.assertAlmostEqual(leaforder.order_cost(Zo, y), ours,
                                                   delta=TOL * max(abs(ours), 1e-300))
                        checked += 1
        self.assertEqual(checked, len(KINDS) * len(METHODS) * 10 * 4)

    def test_program_value_matches_its_order_and_both_root_paths_agree(self):
        """The optimum the program computes equals the cost of the order it returns, with and without the
        cheaper root step."""
        rng = np.random.default_rng(7)
        for kind in ("normal", "integer_ties", "non_metric"):
            for method in METHODS:
                for n in (2, 3, 4, 9, 25):
                    y = distances(kind, n, rng)
                    Z = hierarchy.linkage(y, method=method)
                    D = square(y)
                    Z1, v1 = _dp.olo_exact(Z, y, return_cost=True)
                    Z2, v2 = _dp.olo_exact(Z, y, return_cost=True, root_trick=False)
                    c1 = path_cost(hierarchy.leaves_list(Z1), D)
                    c2 = path_cost(hierarchy.leaves_list(Z2), D)
                    with self.subTest(kind=kind, method=method, n=n):
                        self.assertAlmostEqual(v1, c1, delta=1e-9 * max(c1, 1.0))
                        self.assertAlmostEqual(v2, c2, delta=1e-9 * max(c2, 1.0))
                        self.assertAlmostEqual(c1, c2, delta=1e-9 * max(c1, 1.0))


class SimpleDynamicProgram(unittest.TestCase):
    def test_reference_program_agrees_with_brute_force(self):
        """The test's own program is itself right on small trees."""
        rng = np.random.default_rng(11)
        for kind in KINDS:
            for method in METHODS:
                n = int(rng.integers(2, 10))
                y = distances(kind, n, rng)
                Z = hierarchy.linkage(y, method=method)
                D = square(y)
                with self.subTest(kind=kind, method=method, n=n):
                    a, b = simple_dp_optimum(Z, D), brute_optimum(Z, D)
                    self.assertTrue(at_most(a, b) and at_most(b, a), (a, b))

    def test_n_20_to_70(self):
        """4 sizes x 7 methods x 4 kinds x 4 trees = 448 trees."""
        rng = np.random.default_rng(424242)
        checked = 0
        for n in (20, 33, 50, 70):
            for method in METHODS:
                for kind in ("normal", "integer_ties", "non_metric", "many_zeros"):
                    for _ in range(4):
                        y = distances(kind, n, rng)
                        Z = hierarchy.linkage(y, method=method)
                        D = square(y)
                        ref = simple_dp_optimum(Z, D)
                        Zo = leaforder.optimal_leaf_ordering(Z, y)
                        ours = path_cost(hierarchy.leaves_list(Zo), D)
                        with self.subTest(n=n, method=method, kind=kind):
                            self.assertTrue(at_most(ours, ref) and at_most(ref, ours), (ours, ref))
                        checked += 1
        self.assertEqual(checked, 448)


class NeverCostlierThanScipy(unittest.TestCase):
    def test_against_scipy_on_every_kind(self):
        """leaforder's cost <= scipy's cost on every tree (a fact about leaforder: it is optimal)."""
        rng = np.random.default_rng(99)
        for kind in KINDS:
            for method in METHODS:
                for n in (5, 12, 40, 120):
                    y = distances(kind, n, rng)
                    Z = hierarchy.linkage(y, method=method)
                    Zs = hierarchy.optimal_leaf_ordering(Z, y)
                    Zo = leaforder.optimal_leaf_ordering(Z, y)
                    with self.subTest(kind=kind, method=method, n=n):
                        self.assertTrue(at_most(leaforder.order_cost(Zo, y), leaforder.order_cost(Zs, y)))
                        self.assertTrue(at_most(leaforder.order_cost(Zo, y), leaforder.order_cost(Z, y)))


if __name__ == "__main__":
    unittest.main()
