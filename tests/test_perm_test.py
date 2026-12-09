"""Unit tests for P7 two-sided permutation test, stratified bootstrap CI, and tie check."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluate import auc_safe, boot_ci, check_no_ties, perm_test_auc


class TestPermTestAndBootstrap(unittest.TestCase):
    def test_two_sided_symmetry(self):
        rng = np.random.default_rng(123)
        y = np.array([1] * 10 + [0] * 30)
        s = rng.normal(size=40)
        s[:10] += 0.65

        a_pos, p_pos = perm_test_auc(y, s, B=2000, seed=42)
        a_neg, p_neg = perm_test_auc(y, -s, B=2000, seed=42)
        self.assertAlmostEqual(a_pos + a_neg, 1.0, places=10)
        self.assertAlmostEqual(p_pos, p_neg, places=10)

    def test_finite_permutation_floor_and_null(self):
        y = np.array([1] * 10 + [0] * 30)
        s_perfect = np.concatenate([np.linspace(0.8, 0.99, 10), np.linspace(0.01, 0.2, 30)])
        a, p = perm_test_auc(y, s_perfect, B=500, seed=42)
        self.assertAlmostEqual(a, 1.0, places=10)
        self.assertAlmostEqual(p, 1.0 / 501.0, places=10)

        rng = np.random.default_rng(999)
        s_null = rng.uniform(size=40)
        _, p_null = perm_test_auc(y, s_null, B=500, seed=42)
        self.assertGreater(p_null, 0.1)

    def test_stratified_boot_ci_no_failed_resamples(self):
        rng = np.random.default_rng(7)
        y = np.array([1] * 10 + [0] * 30)
        s = rng.normal(size=40)
        s[:10] += 0.8
        lo, hi, n_ok = boot_ci(auc_safe, y, s, n=200, seed=42)
        self.assertEqual(n_ok, 200)
        self.assertLess(lo, hi)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)

    def test_check_no_ties(self):
        self.assertEqual(check_no_ties([0.1, 0.2, 0.3, 0.4]), (True, 4, 4))
        self.assertEqual(check_no_ties([0.1, 0.2, 0.2, 0.4]), (False, 3, 4))


if __name__ == "__main__":
    unittest.main()
