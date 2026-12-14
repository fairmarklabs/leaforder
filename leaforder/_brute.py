"""Brute force for small trees: the cost of every leaf order a tree allows (one swap choice per merge, 2^(n-1)
orders), used by the demo to get the true optimum. Fine up to about n = 16."""
import numpy as np


def tree_orders(Z):
    """All 2^(n-1) leaf orders that the tree Z allows, one per row of the returned int array."""
    n = Z.shape[0] + 1
    orders = {i: np.array([[i]], dtype=np.int32) for i in range(n)}
    for i in range(n - 1):
        a, b = orders.pop(int(Z[i, 0])), orders.pop(int(Z[i, 1]))
        A = np.repeat(a, len(b), axis=0)
        B = np.tile(b, (len(a), 1))
        orders[n + i] = np.vstack([np.hstack([A, B]), np.hstack([B, A])])
    return orders[2 * n - 2]


def brute_force_optimum(Z, D):
    """Smallest sum of adjacent distances over every order the tree allows. D: square distance matrix."""
    O = tree_orders(Z)
    return float(D[O[:, :-1], O[:, 1:]].sum(axis=1).min())
