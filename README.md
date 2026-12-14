# leaforder

Exact optimal leaf ordering for hierarchical clustering trees: a drop-in for
`scipy.cluster.hierarchy.optimal_leaf_ordering(Z, y, metric)` that returns an order of minimal cost, with numpy and
scipy only.

**On 512 small random trees, scipy 1.18.1's `optimal_leaf_ordering` returned a leaf order that was not optimal for
340 of them; leaforder's order was optimal on all 512.** The trees: 4 linkage methods (single, complete, average,
ward) x n = 5 to 12 points x 16 trees, each built from random normal 3-D points with fixed seeds; the true optimum
of each tree comes from brute force over every leaf order the tree allows.

**On larger trees leaforder was also faster: 5 runs of the command gave 10.86x to 11.43x (average linkage,
n = 2000) and 26.03x to 28.84x (ward linkage, n = 1000)**, the ratio of scipy's time (one call) to leaforder's
fastest of three calls, with scipy's order costing 7.61% and 7.47% more than leaforder's in every run. Tested with
Python 3.13.15, numpy 2.5.3 and scipy 1.18.1 on one Windows laptop (AMD64). These are measurements of those runs,
not a promise for other machines or versions; for small trees leaforder is slower (see "Limits").

    python -m leaforder.demo     # 8.8 to 9.1 s in the 5 runs below; exits 1 if leaforder's order is ever not optimal

Install:

    pip install git+https://github.com/fairmarklabs/leaforder

## Usage

```python
import numpy as np
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import pdist
from leaforder import optimal_leaf_ordering, order_cost

X = np.random.default_rng(0).normal(size=(300, 5))   # 300 observations in 5 dimensions
y = pdist(X)                                          # condensed distance vector
Z = linkage(y, method="average")
Zo = optimal_leaf_ordering(Z, y)                      # same merges, best leaf order
order = leaves_list(Zo)                               # e.g. the row order of a heat map
print(round(order_cost(Z, y), 4))    # 415.2333  (sum of adjacent distances in linkage's own order)
print(round(order_cost(Zo, y), 4))   # 335.8071  (the optimum for this tree)
print(int(np.array_equal(optimal_leaf_ordering(Z, X), Zo)))   # 1  (2-D input = observations, as in scipy)
```

A tree with 4 points, small enough to check by hand:

```python
from scipy.cluster.hierarchy import linkage, leaves_list
from leaforder import optimal_leaf_ordering, order_cost

y = [5.0, 6.0, 7.0, 10.0, 8.0, 9.0]     # d(0,1) d(0,2) d(0,3) d(1,2) d(1,3) d(2,3)
Z = linkage(y, method="complete")
print(order_cost(Z, y))                                  # 21.0  (order 2 3 0 1)
print(order_cost(optimal_leaf_ordering(Z, y), y))        # 19.0  (order 2 0 1 3, the best of the 8 orders)
print(leaves_list(optimal_leaf_ordering(Z, y)).tolist())    # [2, 0, 1, 3]
```

`optimal_leaf_ordering(Z, y, metric='euclidean')`:
- `Z`: a float64 linkage matrix, as returned by `scipy.cluster.hierarchy.linkage`.
- `y`: the condensed distance vector `Z` was built from, or a 2-D array of observation vectors; then the
  distances are `scipy.spatial.distance.pdist(y, metric)`, as in scipy (a 2-D `y` is never read as a square
  distance matrix; a square, symmetric, zero-diagonal `y` gives the same `ClusterWarning` scipy gives).
- Returns a new float64 linkage matrix with the same merges as `Z` (same rows, heights and clusters; only the
  left/right order inside some rows is swapped), valid under `scipy.cluster.hierarchy.is_valid_linkage`.
  `leaves_list` of it is an optimal order.
- Raises `ValueError` for an invalid `Z`, non-finite or malformed distances, or when `Z` and `y` describe different
  numbers of observations (scipy does not check the last one).

`order_cost(Z, y, metric='euclidean')` returns the sum of distances between adjacent leaves of `leaves_list(Z)`,
with the same arguments and checks.

## What it does

A linkage tree with n leaves allows 2^(n-1) leaf orders (each merge may put either side first). leaforder finds the
one with the smallest sum of adjacent distances with the dynamic program of Bar-Joseph, Gifford and Jaakkola (2001):
for every merge and every pair of outer leaves it keeps the cost of the best order of that subtree, computed with
two (min, +) products of blocks of an n x n table, then walks down from the root to choose each merge's side. The
root needs only its two inner ends (O(n^2) work). Time O(n^3) in the worst case, memory O(n^2), all in float64,
in plain numpy (no compiled code of its own).

## Measured

Each run is `python -m leaforder.demo` (the default) on the same laptop, Python 3.13.15, numpy 2.5.3, scipy 1.18.1.
Part 1 printed the same counts in every run (scipy not optimal on 340 of 512, leaforder optimal on 512 of 512).
Times in seconds; scipy is timed once per case, leaforder three times (the fastest is shown).

| run | average n = 2000: scipy | leaforder | ratio | ward n = 1000: scipy | leaforder | ratio | whole command |
|---|---|---|---|---|---|---|---|
| 1 | 4.126 | 0.372 | 11.08x | 1.691 | 0.065 | 26.03x | 9.1 |
| 2 | 4.074 | 0.375 | 10.86x | 1.732 | 0.060 | 28.84x | 9.0 |
| 3 | 4.097 | 0.367 | 11.17x | 1.641 | 0.061 | 26.86x | 8.9 |
| 4 | 4.173 | 0.365 | 11.43x | 1.648 | 0.063 | 26.14x | 9.0 |
| 5 | 4.040 | 0.359 | 11.26x | 1.662 | 0.061 | 27.19x | 8.8 |

Costs (the same in all 5 runs): average n = 2000, scipy 4359.739997, leaforder 4051.423518 (scipy +7.61%); ward
n = 1000, scipy 2303.862639, leaforder 2143.703189 (scipy +7.47%).

Run 1 printed:

```
leaforder 0.1.0 | Python 3.13.15 | numpy 2.5.3 | scipy 1.18.1 | Windows AMD64
Part 1: exactness on small trees (4 methods x n = 5..12 x 16 trees, random normal 3-D points, optimum by brute force)
  single    scipy not optimal per n = 5..12: [2, 6, 9, 14, 12, 13, 15, 15]
  complete  scipy not optimal per n = 5..12: [6, 5, 11, 11, 12, 13, 11, 15]
  average   scipy not optimal per n = 5..12: [7, 11, 7, 10, 11, 13, 14, 16]
  ward      scipy not optimal per n = 5..12: [4, 7, 8, 8, 11, 14, 15, 14]
  scipy 1.18.1: order not optimal on 340 of 512 trees
  leaforder: order optimal on 512 of 512 trees; same merges as the input on 512 of 512
Part 2: speed and cost at size (random normal 10-D points; scipy timed once, leaforder 3 times)
  average linkage, n = 2000:
    scipy        4.126 s (1 run)            cost 4359.739997
    leaforder    0.372 s (min of 3: 0.381, 0.373, 0.372)   cost 4051.423518
    scipy's cost is 7.61% above leaforder's; time ratio scipy / leaforder = 11.08x; leaforder peak traced memory 64 MB
  ward linkage, n = 1000:
    scipy        1.691 s (1 run)            cost 2303.862639
    leaforder    0.065 s (min of 3: 0.065, 0.069, 0.070)   cost 2143.703189
    scipy's cost is 7.47% above leaforder's; time ratio scipy / leaforder = 26.03x; leaforder peak traced memory 19 MB
total wall time 9.1 s
RESULT: OK: leaforder optimal where checked, never costlier than scipy, merges unchanged
```

Other sizes, same machine and versions (`--skip-exactness` skips Part 1; `--n` replaces the two default cases):

| command | runs | scipy s | leaforder s | ratio scipy / leaforder |
|---|---|---|---|---|
| `python -m leaforder.demo --large --skip-exactness` (average, n = 3000) | 1 | 13.945 | 0.968 | 14.41x |
| `python -m leaforder.demo --skip-exactness --large --n 4000` (average) | 1 | 35.758 | 3.924 | 9.11x |
| `python -m leaforder.demo --skip-exactness --method single --n 2000` | 3 | 0.197 to 0.208 | 0.099 to 0.101 | 1.96x to 2.06x |
| `python -m leaforder.demo --skip-exactness --method single --n 500` | 3 | 0.010 to 0.014 | 0.011 to 0.021 | 0.64x to 0.98x |

In those runs scipy's order cost 7.87% (n = 3000), 8.29% (n = 4000), 6.08% (single, n = 2000) and 5.23% (single,
n = 500) more than leaforder's.

## Limits

- **Slower than scipy for small trees.** Average linkage, `python -m leaforder.demo --skip-exactness --n N`, 3 runs
  per size, ratio scipy time / leaforder time:

  | n | 25 | 50 | 100 | 150 | 200 | 300 | 500 | 1000 |
  |---|---|---|---|---|---|---|---|---|
  | ratio | 0.95x to 1.06x | 0.69x to 0.94x | 0.62x to 0.65x | 0.53x to 1.28x | 0.72x to 1.18x | 1.28x to 1.84x | 2.39x to 2.80x | 4.69x to 4.96x |

  In these runs leaforder was faster in every run from n = 300 on, and at n = 200 and below it was slower in at
  least one run of every size; both sides printed 0.005 s or less there.
- **Small gain for single linkage** (chain-like trees): 1.96x to 2.06x at n = 2000 and 0.64x to 0.98x at n = 500
  (3 runs each, table above).
- **Memory grows as n^2.** The program keeps about two n x n float64 tables (16 n^2 bytes: 244 MiB at n = 4000) plus
  the input. The demo traced a peak of 258 MB for one call at n = 4000 (one run of the command in the table above);
  the condensed input `y` itself takes another 8 n (n - 1) / 2 bytes.
- **Time grows as n^3** in the worst case. leaforder's fastest times above for average linkage: 0.069 s
  (n = 1000, fastest of the three runs), 0.359 s (n = 2000), 0.968 s (n = 3000), 3.924 s (n = 4000).
- float64 only; distances must be finite. Input checks are stricter than scipy's (size mismatch, non-integer or
  non-finite entries in `Z` raise `ValueError`).
- The timings are from one laptop with other programs running; absolute times move with load.
- Besides that Windows laptop, the tests and `python -m leaforder.demo` were run in two Linux containers
  (Python 3.12.15, numpy 2.5.2, scipy 1.18.1; Python 3.11.17, numpy 2.4.6, scipy 1.17.1): all tests passed and
  the command ended with its OK line. Nothing was run on macOS.

## How exactness is tested

`python -m unittest discover -s tests` runs 41 tests. Among them:
- brute force over every leaf order the tree allows on 2,240 trees: 7 linkage methods (single, complete, average,
  weighted, centroid, median, ward) x 8 kinds of input (random points; integer distances with many ties; duplicate
  points; all distances equal; half the distances zero; distances x 1e12; distances x 1e-12; random non-metric
  distances) x n = 2 to 11 x 4 trees;
- a separate, deliberately simple dynamic program written inside the tests (full matrices per merge, no code
  shared with the package) on 448 trees with n = 20 to 70;
- on every tested tree: the merges are unchanged, the output is a valid float64 linkage, and leaforder's cost is
  never above scipy's or the input's;
- 2-D input read as observations exactly like `pdist(y, metric)`, `metric` passed through, determinism, every
  input error;
- the demo at small sizes, including its exit codes; it exits 0 if scipy's order happens to be optimal too;
- this README: every count above that can be recomputed quickly is recomputed, and every code block runs.

The tests assert facts about leaforder's result only; none depends on scipy's order being worse.

## Related work

- The algorithm is the dynamic program of Bar-Joseph, Gifford and Jaakkola, "Fast optimal leaf ordering for
  hierarchical clustering", Bioinformatics 17 (Suppl. 1), 2001. The method is theirs; this package is an
  implementation of it.
- That scipy's order can be non-optimal is a known report: scipy issue #11227 (opened 2019-12-16), and issue #11228
  of the same day asks for a faster algorithm. Both were open when checked on 2026-12-13.
- In scipy 1.18.1, `linkage(..., optimal_ordering=True)` calls the same scipy routine, so code that passes that flag
  gets the same order. To use leaforder there, call `linkage(...)` without the flag and pass the result to
  `leaforder.optimal_leaf_ordering`.
- R packages document optimal leaf ordering in compiled code (`seriation`, method "OLO"; `cba`, `order.optimal`),
  and `polo` (last released in 2016) is an earlier Python implementation of the algorithm. None of them was run or
  compared here.
- What this package adds: a tested exact implementation for Python that needs only numpy and scipy, and one command
  that checks it against brute force and against scipy on your own machine.

## License

Apache-2.0. See `LICENSE`.
