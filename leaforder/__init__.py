"""leaforder: exact optimal leaf ordering for hierarchical clustering trees.

    from leaforder import optimal_leaf_ordering, order_cost

optimal_leaf_ordering(Z, y, metric='euclidean') takes the same arguments as
scipy.cluster.hierarchy.optimal_leaf_ordering and returns a linkage matrix with the same merges whose leaf order
has the smallest possible sum of distances between adjacent leaves. order_cost(Z, y) is that sum for any Z.
Run `python -m leaforder.demo` to compare with scipy on this machine.
"""
from ._api import optimal_leaf_ordering, order_cost

__version__ = "0.1.0"
__all__ = ["optimal_leaf_ordering", "order_cost", "__version__"]
