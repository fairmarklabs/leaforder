"""python -m leaforder.demo : compare leaforder with scipy.cluster.hierarchy.optimal_leaf_ordering on this machine.

Part 1 (exactness): 512 small trees = 4 linkage methods (single, complete, average, ward) x n = 5..12 x 16 trees,
each built from random normal 3-D points (fixed seeds). For every tree the true optimum is found by brute force
over all 2^(n-1) leaf orders the tree allows; the demo counts how often scipy's order is not optimal and how often
leaforder's order is optimal (relative tolerance 1e-9).
Part 2 (speed and cost at size): random normal 10-D points (fixed seeds), average linkage n = 2000 and ward
linkage n = 1000. scipy is timed once, leaforder 3 times; both costs, scipy's excess over leaforder in percent and
the time ratio (scipy s / fastest leaforder s) are printed, and the traced peak memory of one extra untimed
leaforder call.

Exit code 1 if leaforder is not optimal on a Part 1 tree, costs more than scipy on a Part 2 case (beyond a
relative 1e-9), or returns different merges than its input; 2 for bad arguments; 0 otherwise. The exit code does
not depend on whether scipy's order is optimal.

Options:
  --trees T        Part 1 trees per (method, n); default 16
  --method M[,M]   Part 1 linkage methods; default single,complete,average,ward (also: weighted, centroid, median).
                   With --n, also the methods of the Part 2 case(s)
  --n N            Part 2 runs one case per --method (default: average) at size N instead of the two default cases
  --seed S         added to every seed; default 0
  --large          adds average n = 3000 to Part 2 and allows --n above 2000 (refused without it)
  --skip-exactness skip Part 1        --skip-speed  skip Part 2
"""
import argparse
import gc
import platform
import sys
import time
import tracemalloc

import numpy as np
import scipy
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist, squareform

from . import __version__, optimal_leaf_ordering, order_cost
from ._brute import brute_force_optimum

ALL_METHODS = ("single", "complete", "average", "ward", "weighted", "centroid", "median")
DEFAULT_METHODS = ("single", "complete", "average", "ward")
SIZES = tuple(range(5, 13))
DEFAULT_TREES = 16
DEFAULT_CASES = (("average", 2000), ("ward", 1000))
LARGE_CASE = ("average", 3000)
MAX_N = 2000                       # Part 2 sizes above this need --large
OUR_RUNS = 3
TOL = 1e-9


def parse_args(argv):
    p = argparse.ArgumentParser(prog="python -m leaforder.demo",
                                description="Compare leaforder with scipy's optimal_leaf_ordering.")
    p.add_argument("--trees", type=int, default=DEFAULT_TREES)
    p.add_argument("--method", type=str, default=None)
    p.add_argument("--n", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--large", action="store_true")
    p.add_argument("--skip-exactness", action="store_true")
    p.add_argument("--skip-speed", action="store_true")
    a = p.parse_args(argv)
    methods = tuple(a.method.split(",")) if a.method else None
    for m in methods or ():
        if m not in ALL_METHODS:
            p.error(f"unknown method {m!r}; choose from {', '.join(ALL_METHODS)}")
    if a.trees < 1:
        p.error("--trees must be at least 1")
    if a.n is not None:
        if a.n < 2:
            p.error("--n must be at least 2")
        if a.n > MAX_N and not a.large:
            p.error(f"--n above {MAX_N} needs --large (the scipy run alone can take minutes)")
    a.part1_methods = methods or DEFAULT_METHODS
    if a.n is not None:
        a.cases = tuple((m, a.n) for m in (methods or ("average",)))
    else:
        a.cases = DEFAULT_CASES + ((LARGE_CASE,) if a.large else ())
    return a


def same_merges(Z, Zo):
    """Same rows, heights, counts and cluster sets: each row holds the same two children, in either order."""
    return (Zo.shape == Z.shape and Zo.dtype == np.float64 and np.array_equal(Zo[:, 2:], Z[:, 2:])
            and np.array_equal(np.sort(Zo[:, :2], axis=1), np.sort(Z[:, :2], axis=1))
            and bool(hierarchy.is_valid_linkage(Zo)))


def part1(methods, trees, seed):
    """Returns (number of trees, scipy not optimal, leaforder optimal, merges kept)."""
    total = scipy_bad = ours_ok = merges_ok = 0
    print(f"Part 1: exactness on small trees ({len(methods)} methods x n = {SIZES[0]}..{SIZES[-1]} x {trees} trees, "
          f"random normal 3-D points, optimum by brute force)")
    for method in methods:
        row = []
        for n in SIZES:
            rng = np.random.default_rng(seed + 10_000 * n + ALL_METHODS.index(method))
            bad = 0
            for _ in range(trees):
                X = rng.normal(size=(n, 3))
                y = pdist(X)
                Z = hierarchy.linkage(y, method=method)
                opt = brute_force_optimum(Z, squareform(y))
                Zs = hierarchy.optimal_leaf_ordering(Z, y)
                Zo = optimal_leaf_ordering(Z, y)
                total += 1
                if order_cost(Zs, y) > opt * (1 + TOL):
                    scipy_bad += 1
                    bad += 1
                ours_ok += order_cost(Zo, y) <= opt * (1 + TOL)
                merges_ok += same_merges(Z, Zo)
            row.append(bad)
        print(f"  {method:<9} scipy not optimal per n = {SIZES[0]}..{SIZES[-1]}: {row}")
    return total, scipy_bad, ours_ok, merges_ok


def part2_case(method, n, seed):
    rng = np.random.default_rng(seed + n)
    X = rng.normal(size=(n, 10))
    y = pdist(X)
    Z = hierarchy.linkage(y, method=method)
    gc.collect()
    t0 = time.perf_counter()
    Zs = hierarchy.optimal_leaf_ordering(Z, y)
    t_scipy = time.perf_counter() - t0
    ts = []
    for _ in range(OUR_RUNS):
        gc.collect()
        t0 = time.perf_counter()
        Zo = optimal_leaf_ordering(Z, y)
        ts.append(time.perf_counter() - t0)
    gc.collect()
    tracemalloc.start()
    Zm = optimal_leaf_ordering(Z, y)
    peak_mb = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    c_s, c_o = order_cost(Zs, y), order_cost(Zo, y)
    ok_cost = c_o <= c_s * (1 + TOL)
    ok_merges = same_merges(Z, Zo) and np.array_equal(Zm, Zo)
    ratio = t_scipy / min(ts)
    print(f"  {method} linkage, n = {n}:")
    print(f"    scipy     {t_scipy:8.3f} s (1 run)            cost {c_s:.6f}")
    print(f"    leaforder {min(ts):8.3f} s (min of {OUR_RUNS}: {', '.join(f'{t:.3f}' for t in ts)})"
          f"   cost {c_o:.6f}")
    print(f"    scipy's cost is {100 * (c_s / c_o - 1):.2f}% above leaforder's; "
          f"time ratio scipy / leaforder = {ratio:.2f}x; leaforder peak traced memory {peak_mb:.0f} MB")
    return ok_cost, ok_merges, ratio


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    t_start = time.perf_counter()
    print(f"leaforder {__version__} | Python {platform.python_version()} | numpy {np.__version__} | "
          f"scipy {scipy.__version__} | {platform.system()} {platform.machine()}")
    failures = []
    if not a.skip_exactness:
        total, scipy_bad, ours_ok, merges_ok = part1(a.part1_methods, a.trees, a.seed)
        print(f"  scipy {scipy.__version__}: order not optimal on {scipy_bad} of {total} trees")
        print(f"  leaforder: order optimal on {ours_ok} of {total} trees; same merges as the input on "
              f"{merges_ok} of {total}")
        if scipy_bad == 0:
            print(f"  scipy {scipy.__version__} was optimal on all {total} trees in this run")
        if ours_ok != total:
            failures.append(f"leaforder not optimal on {total - ours_ok} tree(s)")
        if merges_ok != total:
            failures.append(f"merges changed on {total - merges_ok} tree(s)")
    if not a.skip_speed:
        print("Part 2: speed and cost at size (random normal 10-D points; scipy timed once, leaforder "
              f"{OUR_RUNS} times)")
        for method, n in a.cases:
            ok_cost, ok_merges, _ = part2_case(method, n, a.seed)
            if not ok_cost:
                failures.append(f"leaforder costs more than scipy ({method}, n = {n})")
            if not ok_merges:
                failures.append(f"merges changed ({method}, n = {n})")
    print(f"total wall time {time.perf_counter() - t_start:.1f} s")
    if failures:
        print("RESULT: FAIL: " + "; ".join(failures))
        return 1
    print("RESULT: OK: leaforder optimal where checked, never costlier than scipy, merges unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
