"""Public functions: input checks, then the exact dynamic program in _dp.py."""
import warnings

import numpy as np
from scipy.cluster.hierarchy import ClusterWarning, is_valid_linkage, leaves_list
from scipy.spatial.distance import is_valid_y, num_obs_y, pdist

from ._dp import olo_exact

__all__ = ["optimal_leaf_ordering", "order_cost"]


def _check_linkage(Z):
    try:
        Z = np.asarray(Z)
    except Exception as e:                                   # ragged lists and the like
        raise ValueError(f"Z is not a linkage matrix: {e}") from None
    if Z.dtype != np.float64:
        raise ValueError(f"Z must be a float64 linkage matrix (as returned by scipy.cluster.hierarchy.linkage); "
                         f"got dtype {Z.dtype}")
    try:
        is_valid_linkage(Z, throw=True, name="Z")
    except (TypeError, ValueError) as e:
        raise ValueError(str(e)) from None
    if not np.all(np.isfinite(Z)):
        raise ValueError("Z must contain only finite values.")
    if not np.array_equal(Z[:, :2], np.round(Z[:, :2])):
        raise ValueError("The cluster indices in Z[:, :2] must be whole numbers.")
    return np.ascontiguousarray(Z)


def _condensed(y, metric):
    """y as scipy reads it: a condensed distance vector, or (2-D) observation vectors passed through pdist."""
    try:
        y = np.asarray(y, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"y must be numeric: {e}") from None
    if y.ndim == 1:
        try:
            is_valid_y(y, throw=True, name="y")
        except (TypeError, ValueError) as e:
            raise ValueError(str(e)) from None
    elif y.ndim == 2:
        if (y.shape[0] == y.shape[1] and np.allclose(np.diag(y), 0) and np.all(y >= 0)
                and np.allclose(y, y.T)):
            warnings.warn("The symmetric non-negative hollow observation matrix looks suspiciously like an "
                          "uncondensed distance matrix", ClusterWarning, stacklevel=3)
        y = pdist(y, metric)
    else:
        raise ValueError("`y` must be 1 or 2 dimensional.")
    if not np.all(np.isfinite(y)):
        raise ValueError("The condensed distance matrix must contain only finite values.")
    return np.ascontiguousarray(y)


def _checked(Z, y, metric):
    Z = _check_linkage(Z)
    y = _condensed(y, metric)
    n_obs = num_obs_y(y)
    if n_obs != Z.shape[0] + 1:
        raise ValueError(f"Z describes {Z.shape[0] + 1} observations but y has {n_obs}; "
                         "pass the distances (or observations) Z was built from.")
    return Z, y


def optimal_leaf_ordering(Z, y, metric="euclidean"):
    """Reorder the leaves of a hierarchical clustering so that the sum of distances between adjacent leaves is
    as small as possible, over all orders the tree allows (each merge may swap its two sides).

    Same arguments as scipy.cluster.hierarchy.optimal_leaf_ordering:

    Z : ndarray, float64, shape (n - 1, 4)
        Linkage matrix, as returned by scipy.cluster.hierarchy.linkage.
    y : ndarray
        The condensed distance vector Z was built from, or a 2-D array of n observation vectors; in that case the
        distances are pdist(y, metric).
    metric : str or callable
        Used only when y is 2-D (passed to scipy.spatial.distance.pdist).

    Returns a new float64 linkage matrix with the same merges as Z (same rows, heights and cluster sets; only the
    left/right order of some rows is swapped). Its leaves_list is an optimal leaf order. Raises ValueError for an
    invalid Z, invalid or non-finite distances, or a size mismatch between Z and y.
    """
    Z, y = _checked(Z, y, metric)
    return olo_exact(Z, y)


def order_cost(Z, y, metric="euclidean"):
    """Sum of the distances between adjacent leaves in leaves_list(Z). Same arguments as optimal_leaf_ordering."""
    Z, y = _checked(Z, y, metric)
    n = Z.shape[0] + 1
    order = leaves_list(Z).astype(np.int64)
    a, b = order[:-1], order[1:]
    i, j = np.minimum(a, b), np.maximum(a, b)
    idx = n * i - i * (i + 1) // 2 + (j - i - 1)              # position of (i, j), i < j, in the condensed vector
    return float(y[idx].sum())
