"""The demo command at small sizes: output lines, exit codes, argument rules. Its exit code depends only on
leaforder's own result, never on whether scipy's order is optimal."""
import contextlib
import io
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np                                                       # noqa: E402

import leaforder                                                         # noqa: E402
from leaforder import demo                                               # noqa: E402

SMALL = ["--trees", "2", "--method", "single,ward", "--n", "60"]


def run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = demo.main(argv)
    return code, buf.getvalue()


class Demo(unittest.TestCase):
    def test_small_run_passes_and_prints_the_result_lines(self):
        code, out = run(SMALL)
        self.assertEqual(code, 0, out)
        self.assertIn("Part 1: exactness on small trees (2 methods x n = 5..12 x 2 trees", out)
        self.assertIn("leaforder: order optimal on 32 of 32 trees; same merges as the input on 32 of 32", out)
        self.assertRegex(out, r"scipy \S+: order not optimal on \d+ of 32 trees")
        self.assertIn("single linkage, n = 60:", out)
        self.assertIn("ward linkage, n = 60:", out)
        self.assertRegex(out, r"time ratio scipy / leaforder = [\d.]+x; leaforder peak traced memory \d+ MB")
        self.assertRegex(out, r"leaforder 0\.1\.0 \| Python \S+ \| numpy \S+ \| scipy \S+ \|")
        self.assertRegex(out, r"total wall time [\d.]+ s")
        self.assertTrue(out.rstrip().endswith("merges unchanged"), out[-200:])

    def test_exit_code_does_not_depend_on_scipy_being_optimal(self):
        """If scipy's function were exact, the command still passes and says so."""
        with mock.patch.object(demo.hierarchy, "optimal_leaf_ordering", leaforder.optimal_leaf_ordering):
            code, out = run(SMALL)
        self.assertEqual(code, 0, out)
        self.assertIn("order not optimal on 0 of 32 trees", out)
        self.assertIn("was optimal on all 32 trees in this run", out)

    def test_fails_when_our_order_is_not_optimal(self):
        with mock.patch.object(demo, "optimal_leaf_ordering", lambda Z, y: np.array(Z, dtype=np.float64)):
            code, out = run(["--trees", "4", "--method", "average", "--skip-speed"])
        self.assertEqual(code, 1, out)
        self.assertIn("RESULT: FAIL: leaforder not optimal on", out)

    def test_fails_when_our_cost_is_above_scipy(self):
        def worst(Z, y):                       # keeps the merges, uses the input order
            return np.array(Z, dtype=np.float64)
        with mock.patch.object(demo, "optimal_leaf_ordering", worst):
            code, out = run(["--skip-exactness", "--n", "80"])
        self.assertEqual(code, 1, out)
        self.assertIn("leaforder costs more than scipy (average, n = 80)", out)

    def test_fails_when_merges_change(self):
        def changed(Z, y):
            Zo = leaforder.optimal_leaf_ordering(Z, y)
            Zo[:, 2] = Zo[:, 2] * 2.0
            return Zo
        with mock.patch.object(demo, "optimal_leaf_ordering", changed):
            code, out = run(["--trees", "1", "--method", "complete", "--n", "30"])
        self.assertEqual(code, 1, out)
        self.assertIn("merges changed on 8 tree(s)", out)
        self.assertIn("merges changed (complete, n = 30)", out)

    def test_argument_rules(self):
        for argv in (["--n", "2001"], ["--n", "3000"], ["--method", "nope"], ["--trees", "0"], ["--n", "1"]):
            with self.subTest(argv=argv):
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as cm:
                        demo.parse_args(argv)
                self.assertEqual(cm.exception.code, 2)
        a = demo.parse_args([])
        self.assertEqual(a.cases, (("average", 2000), ("ward", 1000)))
        self.assertEqual(a.part1_methods, ("single", "complete", "average", "ward"))
        self.assertEqual(demo.parse_args(["--large"]).cases, (("average", 2000), ("ward", 1000), ("average", 3000)))
        self.assertEqual(demo.parse_args(["--large", "--n", "4000"]).cases, (("average", 4000),))
        self.assertEqual(demo.parse_args(["--method", "single,ward", "--n", "500"]).cases,
                         (("single", 500), ("ward", 500)))
        self.assertEqual(demo.parse_args(["--method", "single"]).cases, (("average", 2000), ("ward", 1000)))

    def test_skip_both_parts(self):
        code, out = run(["--skip-exactness", "--skip-speed"])
        self.assertEqual(code, 0)
        self.assertNotIn("Part 1", out)
        self.assertNotIn("Part 2", out)


if __name__ == "__main__":
    unittest.main()
