"""Reference answers written for the tests only; nothing here is imported from the package.

- all_orders / brute_optimum: every leaf order a tree allows, by plain recursion (2^(n-1) orders).
- simple_dp_optimum: a plain dynamic program over the tree. For every node it keeps a full matrix over the node's
  own leaves (original labels, no relabelling): best[a, b] = cheapest order of the node that starts at leaf a and
  ends at leaf b, +inf where no such order exists. Only the optimal value is returned.
- path_cost: sum of adjacent distances of an order, from a square matrix.
- distances: test inputs of several kinds (ties, duplicates, zeros, extreme scales, non-metric values).
"""
import numpy as np
from scipy.spatial.distance import pdist, squareform


METHODS = ("single", "complete", "average", "weighted", "centroid", "median", "ward")
KINDS = ("normal", "integer_ties", "duplicate_points", "all_equal", "many_zeros", "scaled_1e12", "scaled_1e-12",
         "non_metric")


def distances(kind, n, rng):
    """A condensed distance vector of n points of the given kind."""
    m = n * (n - 1) // 2
    if kind == "normal":
        return pdist(rng.normal(size=(n, 3)))
    if kind == "integer_ties":                       # many exact ties
        return rng.integers(1, 4, size=m).astype(np.float64)
    if kind == "duplicate_points":                   # some points repeated exactly: zero distances between them
        X = rng.normal(size=(max(1, n // 2), 2))
        return pdist(X[rng.integers(0, len(X), size=n)])
    if kind == "all_equal":
        return np.full(m, 2.5)
    if kind == "many_zeros":
        return np.where(rng.random(m) < 0.5, 0.0, rng.random(m))
    if kind == "scaled_1e12":
        return pdist(rng.normal(size=(n, 3))) * 1e12
    if kind == "scaled_1e-12":
        return pdist(rng.normal(size=(n, 3))) * 1e-12
    if kind == "non_metric":                         # independent uniform values: triangle inequality not kept
        return rng.random(m)
    raise ValueError(kind)


def square(y):
    return squareform(np.asarray(y, dtype=np.float64), checks=False)


def path_cost(order, D):
    return float(sum(D[order[i], order[i + 1]] for i in range(len(order) - 1)))


def children(Z):
    n = Z.shape[0] + 1
    return n, {n + i: (int(Z[i, 0]), int(Z[i, 1])) for i in range(n - 1)}


def all_orders(Z):
    n, kids = children(Z)

    def rec(v):
        if v < n:
            return [[v]]
        left, right = rec(kids[v][0]), rec(kids[v][1])
        out = []
        for a in left:
            for b in right:
                out.append(a + b)
                out.append(b + a)
        return out
    return rec(2 * n - 2)


def brute_optimum(Z, D):
    return min(path_cost(o, D) for o in all_orders(Z))


def simple_dp_optimum(Z, D):
    n, kids = children(Z)
    leaves = {i: [i] for i in range(n)}
    best = {i: np.zeros((1, 1)) for i in range(n)}
    for v in range(n, 2 * n - 1):
        a, b = kids[v]
        la, lb = leaves[a], leaves[b]
        A, B = best[a], best[b]
        # C[u, w] = min over m (end of a), k (start of b) of A[u, m] + D[m, k] + B[k, w]
        T = (A[:, :, None] + D[np.ix_(la, lb)][None, :, :]).min(axis=1)      # |a| x |b|: start u, b entered at k
        C = (T[:, :, None] + B[None, :, :]).min(axis=1)                     # |a| x |b|: start u, end w
        size = len(la) + len(lb)
        M = np.full((size, size), np.inf)
        M[:len(la), len(la):] = C
        M[len(la):, :len(la)] = C.T                                         # the mirrored order, same cost
        leaves[v] = la + lb
        best[v] = M
        del leaves[a], leaves[b], best[a], best[b]
    return float(best[2 * n - 2].min())
