"""The interface: same input meaning as scipy.cluster.hierarchy.optimal_leaf_ordering, merges kept, valid output,
determinism, and every input error path."""
import os
import sys
import unittest
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np                                                       # noqa: E402
from scipy.cluster import hierarchy                                      # noqa: E402
from scipy.spatial.distance import pdist, squareform                     # noqa: E402

import leaforder                                                         # noqa: E402
from leaforder import optimal_leaf_ordering, order_cost                  # noqa: E402
from reference import METHODS, distances, path_cost                     # noqa: E402


def merges_kept(Z, Zo):
    return (Zo.shape == Z.shape and np.array_equal(Zo[:, 2:], Z[:, 2:])
            and np.array_equal(np.sort(Zo[:, :2], axis=1), np.sort(Z[:, :2], axis=1)))


def cluster_sets(Z):
    n = Z.shape[0] + 1
    sets = {i: frozenset([i]) for i in range(n)}
    for i in range(n - 1):
        sets[n + i] = sets[int(Z[i, 0])] | sets[int(Z[i, 1])]
    return [sets[n + i] for i in range(n - 1)]


def partition(labels):
    groups = {}
    for i, lab in enumerate(labels):
        groups.setdefault(int(lab), []).append(i)
    return sorted(groups.values())


class Output(unittest.TestCase):
    def test_merges_kept_valid_float64_input_untouched(self):
        rng = np.random.default_rng(1)
        for method in METHODS:
            for n in (2, 3, 7, 60, 301):
                y = distances("normal", n, rng)
                Z = hierarchy.linkage(y, method=method)
                Z_before, y_before = Z.copy(), y.copy()
                Zo = optimal_leaf_ordering(Z, y)
                with self.subTest(method=method, n=n):
                    self.assertEqual(Zo.dtype, np.float64)
                    self.assertTrue(hierarchy.is_valid_linkage(Zo))
                    self.assertTrue(merges_kept(Z, Zo))
                    self.assertEqual(cluster_sets(Z), cluster_sets(Zo))
                    for k in (2, 3, 5):               # same flat clusters (labels may be numbered differently)
                        self.assertEqual(partition(hierarchy.fcluster(Z, k, "maxclust")),
                                         partition(hierarchy.fcluster(Zo, k, "maxclust")))
                    self.assertEqual(sorted(hierarchy.leaves_list(Zo)), list(range(n)))
                    np.testing.assert_array_equal(Z, Z_before)
                    np.testing.assert_array_equal(y, y_before)
                    self.assertIsNot(Zo, Z)

    def test_deterministic(self):
        rng = np.random.default_rng(2)
        for kind in ("normal", "integer_ties", "all_equal", "many_zeros"):
            y = distances(kind, 90, rng)
            Z = hierarchy.linkage(y, method="average")
            a = optimal_leaf_ordering(Z, y)
            b = optimal_leaf_ordering(Z.copy(), y.copy())
            with self.subTest(kind=kind):
                np.testing.assert_array_equal(a, b)

    def test_already_optimal_input_stays_optimal(self):
        rng = np.random.default_rng(3)
        y = distances("normal", 50, rng)
        Z = hierarchy.linkage(y, method="complete")
        Zo = optimal_leaf_ordering(Z, y)
        self.assertEqual(order_cost(optimal_leaf_ordering(Zo, y), y), order_cost(Zo, y))

    def test_order_cost_is_the_sum_of_adjacent_distances(self):
        rng = np.random.default_rng(4)
        for n in (2, 3, 10, 77):
            y = distances("non_metric", n, rng)
            Z = hierarchy.linkage(y, method="weighted")
            order = hierarchy.leaves_list(Z)
            D = squareform(y)
            with self.subTest(n=n):
                self.assertAlmostEqual(order_cost(Z, y), sum(D[order[i], order[i + 1]] for i in range(n - 1)),
                                       delta=1e-12 * n)

    def test_two_and_three_points(self):
        Z = hierarchy.linkage([1.0], method="single")
        np.testing.assert_array_equal(optimal_leaf_ordering(Z, [1.0]), Z)
        self.assertEqual(order_cost(Z, [1.0]), 1.0)
        y = np.array([1.0, 5.0, 2.0])                 # d01 = 1, d02 = 5, d12 = 2
        Z = hierarchy.linkage(y, method="single")
        self.assertEqual(order_cost(optimal_leaf_ordering(Z, y), y), 3.0)

    def test_version(self):
        self.assertEqual(leaforder.__version__, "0.1.0")


class InputMeaning(unittest.TestCase):
    def test_observations_2d_same_as_their_pdist(self):
        rng = np.random.default_rng(5)
        for method in ("single", "average", "ward"):
            X = rng.normal(size=(40, 4))
            Z = hierarchy.linkage(X, method=method)
            with self.subTest(method=method):
                np.testing.assert_array_equal(optimal_leaf_ordering(Z, X), optimal_leaf_ordering(Z, pdist(X)))
                self.assertEqual(order_cost(Z, X), order_cost(Z, pdist(X)))

    def test_2d_input_is_observations_not_a_square_matrix(self):
        """A 2-D y is read as observation vectors (as scipy does), even when it looks like a distance matrix."""
        rng = np.random.default_rng(6)
        X = rng.normal(size=(12, 2))
        y = pdist(X)
        S = squareform(y)
        Z = hierarchy.linkage(y, method="average")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            got = optimal_leaf_ordering(Z, S)
        self.assertTrue(any(issubclass(x.category, hierarchy.ClusterWarning) for x in w))
        np.testing.assert_array_equal(got, optimal_leaf_ordering(Z, pdist(S)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(order_cost(Z, S), order_cost(Z, pdist(S)))

    def test_metric_is_passed_to_pdist(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(30, 3))
        for metric in ("cityblock", "chebyshev", "cosine", lambda u, v: float(np.abs(u - v).max() ** 0.5)):
            Z = hierarchy.linkage(pdist(X, metric), method="average")
            with self.subTest(metric=metric):
                Zo = optimal_leaf_ordering(Z, X, metric=metric)
                np.testing.assert_array_equal(Zo, optimal_leaf_ordering(Z, pdist(X, metric)))
                D = squareform(pdist(X, metric))
                self.assertAlmostEqual(order_cost(Zo, X, metric=metric), path_cost(hierarchy.leaves_list(Zo), D),
                                       delta=1e-9)

    def test_metric_ignored_for_condensed_input(self):
        rng = np.random.default_rng(9)
        y = distances("normal", 25, rng)
        Z = hierarchy.linkage(y, method="complete")
        np.testing.assert_array_equal(optimal_leaf_ordering(Z, y, metric="cityblock"), optimal_leaf_ordering(Z, y))

    def test_list_inputs(self):
        y = [5.0, 6.0, 7.0, 10.0, 8.0, 9.0]
        Z = hierarchy.linkage(y, method="complete")
        np.testing.assert_array_equal(optimal_leaf_ordering(Z.tolist(), y), optimal_leaf_ordering(Z, np.array(y)))
        self.assertEqual(order_cost(Z.tolist(), y), order_cost(Z, np.array(y)))


class InputErrors(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(10)
        self.X = rng.normal(size=(6, 2))
        self.y = pdist(self.X)
        self.Z = hierarchy.linkage(self.y, method="average")

    def assertBoth(self, Z, y, msg, **kw):
        for f in (optimal_leaf_ordering, order_cost):
            with self.subTest(f=f.__name__, msg=msg):
                with self.assertRaisesRegex(ValueError, msg):
                    f(Z, y, **kw)

    def test_linkage_errors(self):
        Z, y = self.Z, self.y
        self.assertBoth(Z.astype(np.float32), y, "float64")
        self.assertBoth(Z.astype(np.int64), y, "float64")
        self.assertBoth(Z[:, :3], y, "4 columns")
        self.assertBoth(Z.ravel(), y, "two-dimensional")
        self.assertBoth(np.zeros((0, 4)), y, "at least two")
        bad = Z.copy(); bad[0, 0] = -1
        self.assertBoth(bad, y, "negative indices")
        bad = Z.copy(); bad[0, 2] = -1
        self.assertBoth(bad, y, "negative distances")
        bad = Z.copy(); bad[0, 1] = 9
        self.assertBoth(bad, y, "before it is formed")
        bad = Z.copy(); bad[1, :2] = Z[0, :2]
        self.assertBoth(bad, y, "more than once")
        bad = Z.copy(); bad[-1, 2] = np.nan
        self.assertBoth(bad, y, "finite")
        bad = Z.copy(); bad[-1, 2] = np.inf
        self.assertBoth(bad, y, "finite")
        bad = Z.copy(); bad[0, 0] += 0.5
        self.assertBoth(bad, y, "whole numbers")
        self.assertBoth([[0, 1], [2]], y, "linkage")

    def test_distance_errors(self):
        Z, y = self.Z, self.y
        self.assertBoth(Z, y[:-1], "binomial")
        bad = y.copy(); bad[3] = np.nan
        self.assertBoth(Z, bad, "finite")
        bad = y.copy(); bad[3] = np.inf
        self.assertBoth(Z, bad, "finite")
        self.assertBoth(Z, y.reshape(1, 1, -1), "1 or 2 dimensional")
        self.assertBoth(Z, ["a"] * len(y), "numeric")
        X = self.X.copy(); X[0, 0] = np.nan
        self.assertBoth(Z, X, "finite")

    def test_size_mismatch(self):
        Z = self.Z
        self.assertBoth(Z, pdist(np.ones((7, 2)) * np.arange(7)[:, None]), "6 observations but y has 7")
        self.assertBoth(Z, self.X[:5], "6 observations but y has 5")
        self.assertBoth(Z, np.zeros(3), "6 observations but y has 3")

    def test_unknown_metric(self):
        self.assertBoth(self.Z, self.X, "(?i)metric", metric="no-such-metric")


if __name__ == "__main__":
    unittest.main()
