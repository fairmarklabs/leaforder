"""The counts and figures README.md states are recomputed here where that is quick, and the measured ones are
checked against each other and against the format the demo prints, so a number that went stale fails a test.
Counts about scipy's result are compared only when the installed scipy is the version the README names."""
import contextlib
import io
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np                                                       # noqa: E402
import scipy                                                             # noqa: E402
from scipy.cluster import hierarchy                                      # noqa: E402
from scipy.spatial.distance import pdist                                 # noqa: E402

import leaforder                                                         # noqa: E402
from leaforder import demo                                               # noqa: E402
import reference                                                         # noqa: E402

with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as _f:
    RAW = _f.read()
TEXT = re.sub(r"\s+", " ", RAW)                       # one line: sentences may wrap anywhere


def find(pattern, text=TEXT):
    m = re.search(pattern, text)
    assert m is not None, f"README no longer contains {pattern!r}"
    return m.groups()


def readme_scipy_version():
    v, = find(r"scipy (\S+)'s `optimal_leaf_ordering` returned")
    return v


SAME_SCIPY = scipy.__version__ == readme_scipy_version()


def run_table():
    rows = re.findall(r"^\| (\d) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)x \| ([\d.]+) \| ([\d.]+) \| ([\d.]+)x \| ([\d.]+) \|$",
                      RAW, re.M)
    return [[int(r[0])] + [float(x) for x in r[1:]] for r in rows]


def demo_block():
    blocks = re.findall(r"Run 1 printed:\n\n```\n(.*?)```", RAW, re.S)
    assert len(blocks) == 1
    return blocks[0].rstrip("\n").split("\n")


def shape(line):
    if line.startswith("leaforder ") and "| Python" in line:
        return "VERSIONS"
    return re.sub(r"\s+", " ", re.sub(r"\d+(\.\d+)?", "#", line)).strip()


class Headline(unittest.TestCase):
    def test_part1_counts(self):
        total_s, bad, all_s = find(r"On (\d+) small random trees, scipy \S+ `optimal_leaf_ordering` returned a leaf "
                                   r"order that was not optimal for (\d+) of them; leaforder's order was optimal "
                                   r"on all (\d+)\.")
        nm, lo, hi, trees = find(r"The trees: (\d) linkage methods \(single, complete, average, ward\) x "
                                 r"n = (\d+) to (\d+) points x (\d+) trees")
        self.assertEqual(int(nm), len(demo.DEFAULT_METHODS))
        self.assertEqual((int(lo), int(hi)), (demo.SIZES[0], demo.SIZES[-1]))
        self.assertEqual(int(trees), demo.DEFAULT_TREES)
        with contextlib.redirect_stdout(io.StringIO()):
            total, scipy_bad, ours_ok, merges_ok = demo.part1(demo.DEFAULT_METHODS, demo.DEFAULT_TREES, 0)
        self.assertEqual(total, int(total_s))
        self.assertEqual(int(all_s), total)
        self.assertEqual(ours_ok, total)
        self.assertEqual(merges_ok, total)
        if SAME_SCIPY:
            self.assertEqual(scipy_bad, int(bad))
        # the demo output quoted in the README states the same counts
        block = "\n".join(demo_block())
        self.assertIn(f"order not optimal on {bad} of {total_s} trees", block)
        self.assertIn(f"leaforder: order optimal on {all_s} of {total_s} trees", block)
        self.assertIn(f"scipy not optimal on {bad} of {total_s}, leaforder optimal on {all_s} of {total_s}", TEXT)

    def test_speed_ranges_match_the_run_table(self):
        rows = run_table()
        n_runs, = find(r"(\d+) runs of the command gave")
        self.assertEqual(len(rows), int(n_runs))
        self.assertEqual([r[0] for r in rows], list(range(1, len(rows) + 1)))
        a_lo, a_hi, a_n, w_lo, w_hi, w_n = find(r"gave ([\d.]+)x to ([\d.]+)x \(average linkage, n = (\d+)\) and "
                                                r"([\d.]+)x to ([\d.]+)x \(ward linkage, n = (\d+)\)")
        self.assertEqual(((("average", int(a_n)), ("ward", int(w_n)))), demo.DEFAULT_CASES)
        self.assertEqual((float(a_lo), float(a_hi)), (min(r[3] for r in rows), max(r[3] for r in rows)))
        self.assertEqual((float(w_lo), float(w_hi)), (min(r[6] for r in rows), max(r[6] for r in rows)))
        for r in rows:
            with self.subTest(run=r[0]):
                self.assertAlmostEqual(r[1] / r[2], r[3], delta=0.02 * r[3])   # times are rounded to 1 ms
                self.assertAlmostEqual(r[4] / r[5], r[6], delta=0.02 * r[6])
        lo, hi, k = find(r"python -m leaforder\.demo # ([\d.]+) to ([\d.]+) s in the (\d+) runs below")
        self.assertEqual(int(k), len(rows))
        self.assertEqual((float(lo), float(hi)), (min(r[7] for r in rows), max(r[7] for r in rows)))
        self.assertIn(f"leaforder three times", TEXT)
        self.assertEqual(demo.OUR_RUNS, 3)

    def test_versions(self):
        py, npv, spv = find(r"Tested with Python (\S+), numpy (\S+) and scipy (\S+) on one")
        self.assertEqual(spv, readme_scipy_version())
        self.assertIn(f"Python {py}, numpy {npv}, scipy {spv}", TEXT)
        self.assertEqual(demo_block()[0], f"leaforder {leaforder.__version__} | Python {py} | numpy {npv} | "
                                          f"scipy {spv} | Windows AMD64")


class QuotedDemoOutput(unittest.TestCase):
    def test_every_quoted_line_has_the_demo_format(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = demo.main(["--trees", "1", "--method", "single,complete,average,ward", "--n", "40"])
        self.assertEqual(code, 0)
        printed = {shape(x) for x in buf.getvalue().splitlines()}
        for line in demo_block():
            with self.subTest(line=line):
                self.assertIn(shape(line), printed)

    def test_quoted_run_is_row_1_of_the_table(self):
        block = "\n".join(demo_block())
        r = run_table()[0]
        s = re.findall(r"scipy +([\d.]+) s \(1 run\)", block)
        o = re.findall(r"leaforder +([\d.]+) s \(min of 3", block)
        q = re.findall(r"= ([\d.]+)x;", block)
        w, = re.findall(r"total wall time ([\d.]+) s", block)
        self.assertEqual([float(x) for x in s], [r[1], r[4]])
        self.assertEqual([float(x) for x in o], [r[2], r[5]])
        self.assertEqual([float(x) for x in q], [r[3], r[6]])
        self.assertEqual(float(w), r[7])


class Costs(unittest.TestCase):
    def test_costs_of_the_two_default_cases(self):
        stated = find(r"average n = (\d+), scipy ([\d.]+), leaforder ([\d.]+) \(scipy \+([\d.]+)%\); ward n = (\d+), "
                      r"scipy ([\d.]+), leaforder ([\d.]+) \(scipy \+([\d.]+)%\)")
        a_pct, w_pct = find(r"scipy's order costing ([\d.]+)% and ([\d.]+)% more than leaforder's")
        self.assertEqual((a_pct, w_pct), (stated[3], stated[7]))
        block = "\n".join(demo_block())
        for (method, n), (n_s, c_s, c_o, pct) in zip(demo.DEFAULT_CASES, (stated[:4], stated[4:])):
            with self.subTest(method=method):
                self.assertEqual(int(n_s), n)
                self.assertIn(f"cost {c_s}", block)
                self.assertIn(f"cost {c_o}", block)
                self.assertIn(f"scipy's cost is {pct}% above", block)
                y = pdist(np.random.default_rng(n).normal(size=(n, 10)))      # the demo's data, seed 0
                Z = hierarchy.linkage(y, method=method)
                ours = leaforder.order_cost(leaforder.optimal_leaf_ordering(Z, y), y)
                self.assertAlmostEqual(ours, float(c_o), delta=1e-6 * ours)
                self.assertAlmostEqual(100 * (float(c_s) / float(c_o) - 1), float(pct), delta=0.005)
                if SAME_SCIPY:
                    theirs = leaforder.order_cost(hierarchy.optimal_leaf_ordering(Z, y), y)
                    self.assertAlmostEqual(theirs, float(c_s), delta=1e-6 * theirs)


class Limits(unittest.TestCase):
    def test_crossover_table_and_its_sentence(self):
        sizes = [int(x) for x in find(r"\| n \| ((?:\d+ \| )+)")[0].strip(" |").split(" | ")]
        cells = re.search(r"^ *\| ratio \| (.*?) \|\s*$", RAW, re.M).group(1).split(" | ")
        self.assertEqual(len(sizes), len(cells))
        ranges = {n: tuple(float(x) for x in re.fullmatch(r"([\d.]+)x to ([\d.]+)x", c).groups())
                  for n, c in zip(sizes, cells)}
        first, = find(r"leaforder was faster in every run from n = (\d+) on")
        below, = find(r"at n = (\d+) and below it was slower in at least one run of every size")
        for n, (lo, hi) in ranges.items():
            with self.subTest(n=n):
                self.assertLessEqual(lo, hi)
                if n >= int(first):
                    self.assertGreater(lo, 1.0)
                if n <= int(below):
                    self.assertLess(lo, 1.0)
        self.assertEqual(sorted(ranges), sizes)

    def test_memory_formula(self):
        mib, = find(r"16 n\^2 bytes: (\d+) MiB at n = 4000")
        self.assertEqual(int(mib), round(16 * 4000 ** 2 / 2 ** 20))
        traced, = find(r"The demo traced a peak of (\d+) MB for one call at n = 4000")
        self.assertGreaterEqual(int(traced), int(mib))         # the two tables are part of what was traced

    def test_other_size_commands_parse_and_n_4000_needs_large(self):
        cmds = re.findall(r"`python -m leaforder\.demo((?: --[a-z-]+(?: \d+| [a-z,]+)?)*)`", TEXT)
        self.assertGreaterEqual(len(cmds), 4)
        for c in cmds:
            with self.subTest(cmd=c):
                demo.parse_args(c.split())
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                demo.parse_args(["--skip-exactness", "--n", "4000"])
        self.assertEqual(demo.LARGE_CASE, ("average", 3000))

    def test_fastest_times_in_the_limits_list_appear_in_the_tables(self):
        t2000, t3000, t4000 = find(r"([\d.]+) s \(n = 2000\), ([\d.]+) s \(n = 3000\), ([\d.]+) s \(n = 4000\)")
        self.assertEqual(float(t2000), min(r[2] for r in run_table()))
        self.assertIn(f"| {t3000} | 14.41x |", RAW)
        self.assertIn(f"| {t4000} | 9.11x |", RAW)


class TestCounts(unittest.TestCase):
    def test_number_of_tests(self):
        n, = find(r"runs (\d+) tests\. ")
        here = os.path.join(ROOT, "tests")
        suite = unittest.TestLoader().discover(here, top_level_dir=here)
        self.assertEqual(int(n), suite.countTestCases())

    def test_tree_counts_and_kinds(self):
        brute, = find(r"brute force over every leaf order the tree allows on ([\d,]+) trees: 7 linkage methods")
        self.assertEqual(int(brute.replace(",", "")), len(reference.METHODS) * len(reference.KINDS) * 10 * 4)
        nm, nk, lo, hi, per = find(r"on [\d,]+ trees: (\d) linkage methods .*? x (\d) kinds of input .*? x "
                                   r"n = (\d+) to (\d+) x (\d) trees")
        self.assertEqual((int(nm), int(nk), int(lo), int(hi), int(per)),
                         (len(reference.METHODS), len(reference.KINDS), 2, 11, 4))
        dp, a, b = find(r"on (\d+) trees with n = (\d+) to (\d+)")
        self.assertEqual(int(dp), 4 * len(reference.METHODS) * 4 * 4)
        self.assertEqual((int(a), int(b)), (20, 70))
        with open(os.path.join(ROOT, "tests", "test_exactness.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn("for n in range(2, 12):", src)
        self.assertIn("for n in (20, 33, 50, 70):", src)
        self.assertIn(f"= {brute.replace(',', '')} trees", src)
        self.assertIn(f"= {dp} trees", src)


if __name__ == "__main__":
    unittest.main()
