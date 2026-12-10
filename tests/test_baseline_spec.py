"""Unit tests for P4/P5 baseline specification, greedy matching, and fixed-K variance decomposition."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision.egfr_revision_stats import (
    BaselineSpec,
    MatchSpec,
    fit_baseline,
    greedy_match,
    r15_explain_oof_drop,
    r15_fixedk_variance,
    r15_matching,
    r25_backbones,
)


class TestBaselineAndMatching(unittest.TestCase):
    def _make_patients(self) -> pd.DataFrame:
        rng = np.random.default_rng(42)
        n_dev, n_ho = 60, 20
        dev_labels = [1] * 15 + [0] * 45
        ho_labels = [1] * 5 + [0] * 15
        dev_tss = ["05", "44", "55", "69"] * 15
        ho_tss = ["05", "44", "99", "38"] * 5  # '99' and '38' unseen in dev
        df = pd.DataFrame(
            {
                "patient_id": [f"TCGA-{t}-{1000+i}" for i, t in enumerate(dev_tss + ho_tss)],
                "label": dev_labels + ho_labels,
                "split": ["dev"] * n_dev + ["holdout"] * n_ho,
                "fold": [i % 5 for i in range(n_dev)] + [np.nan] * n_ho,
                "K": rng.integers(3000, 80000, size=n_dev + n_ho),
                "tss": dev_tss + ho_tss,
                "dense_s42": rng.uniform(0.05, 0.95, size=n_dev + n_ho),
            }
        )
        return df

    def test_fit_baseline_handles_unseen_tss_and_infold_scaling(self):
        pat = self._make_patients()
        tr = pat[pat.split == "dev"]
        te = pat[pat.split == "holdout"]
        spec = BaselineSpec(C=1.0, penalty="l2", fit_intercept=True, class_weight=None, solver="lbfgs")
        for kind in ("site", "count", "both"):
            probs, logits = fit_baseline(tr, te, kind, spec=spec)
            self.assertEqual(len(probs), len(te))
            self.assertEqual(len(logits), len(te))
            self.assertTrue(np.all(np.isfinite(probs)))
            self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_fit_baseline_identical_sites_tie_at_12_decimals(self):
        # Two TSS sites with identical counts and mutant counts must tie identically (12 decimals).
        tr = pd.DataFrame(
            {
                "tss": ["A1"] * 13 + ["B2"] * 13 + ["C3"] * 10,
                "label": [1, 1] + [0] * 11 + [1, 1] + [0] * 11 + [1] * 4 + [0] * 6,
                "K": [10000] * 36,
            }
        )
        te = pd.DataFrame({"tss": ["A1", "B2", "C3"], "label": [1, 0, 0], "K": [10000, 10000, 10000]})
        probs, _ = fit_baseline(tr, te, "site", spec=BaselineSpec())
        self.assertEqual(probs[0], probs[1])
        self.assertAlmostEqual(probs[0], round(float(probs[0]), 12), places=15)

    def test_greedy_match_orders_and_set_id(self):
        pat = self._make_patients()
        dev = pat[pat.split == "dev"].copy()
        dev["bl_site"] = 0.25
        dev["bl_count"] = 0.25
        hold = pat[pat.split == "holdout"].copy()
        hold["bl_site"] = 0.25
        hold["bl_count"] = 0.25

        for order in ("ascending_K", "descending_K", "random"):
            m1 = greedy_match(dev, MatchSpec(ratio=1, order=order, replace=False))
            self.assertEqual(len(m1), 30)  # 15 mut + 15 wt
            self.assertEqual(m1["patient_id"].nunique(), 30)
            self.assertEqual(m1.groupby("set_id").size().unique().tolist(), [2])

            m2 = greedy_match(dev, MatchSpec(ratio=2, order=order, replace=False))
            self.assertEqual(len(m2), 45)  # 15 mut + 30 wt
            self.assertEqual(m2["patient_id"].nunique(), 45)
            self.assertEqual(m2.groupby("set_id").size().unique().tolist(), [3])

        summ, sets_df = r15_matching(
            dev, hold, [MatchSpec(ratio=1, order="ascending_K")], return_sets=True
        )
        self.assertEqual(len(summ), 2)
        self.assertIn("set_id", sets_df.columns)
        self.assertIn("ascending_K", summ["order"].values)

    def test_fixedk_variance_decomposition(self):
        pat = self._make_patients()
        rng = np.random.default_rng(10)
        rows = []
        for seed in (42, 43, 44):
            for run in range(5):
                for r in pat.itertuples():
                    base = 0.7 if r.label == 1 else 0.3
                    score = float(np.clip(base + rng.normal(0, 0.15) + 0.05 * (seed - 43), 0.01, 0.99))
                    rows.append((r.patient_id, r.split, seed, run, score))
        fk = pd.DataFrame(rows, columns=["patient_id", "split", "seed", "run", "score"])
        var_df, per_df = r15_fixedk_variance(fk, pat)
        self.assertEqual(len(per_df), 2 * 3 * 5)
        self.assertEqual(set(var_df["split"]), {"dev", "holdout"})
        self.assertTrue((var_df["SD_MonteCarlo"] >= 0).all())
        self.assertTrue((var_df["SD_seed"] >= 0).all())

    def test_r15_explain_oof_drop_uses_fullbag_oof_seeds(self):
        pat = self._make_patients()
        dev = pat[pat.split == "dev"].copy()
        dev["dense_s42"] = 0.5  # sentinel different from fullbag_oof_seeds
        fk = pd.DataFrame(
            {
                "patient_id": list(dev["patient_id"]) * 2,
                "split": ["dev"] * (2 * len(dev)),
                "seed": [42] * len(dev) + [43] * len(dev),
                "run": [0] * (2 * len(dev)),
                "score": np.concatenate([np.where(dev.label == 1, 0.72, 0.28), np.where(dev.label == 1, 0.70, 0.30)]),
            }
        )
        fb = pd.DataFrame(
            {
                "patient_id": dev["patient_id"],
                "dense_s42": np.where(dev.label == 1, 0.80, 0.20),
                "dense_s43": np.where(dev.label == 1, 0.78, 0.22),
            }
        )
        _, meta = r15_explain_oof_drop(dev, fk, fullbag_df=fb)
        self.assertIn("fullbag_oof_seeds", meta["fullbag_source"])
        self.assertAlmostEqual(meta["fullbag_OOF_AUROC_mean_pred"], 1.0)
        self.assertIn("42", meta["per_seed_full_vs_fixedk"])

    def test_r25_backbones_works_on_three_oof_seeds(self):
        pat = self._make_patients()
        dev = pat[pat.split == "dev"].copy().reset_index(drop=True)
        rng = np.random.default_rng(7)
        for s in (42, 43, 44):
            dev[f"uni_s{s}"] = np.clip(np.where(dev.label == 1, 0.72, 0.28) + rng.normal(0, 0.12, len(dev)), 0.01, 0.99)
            dev[f"dense_s{s}"] = np.clip(np.where(dev.label == 1, 0.58, 0.42) + rng.normal(0, 0.15, len(dev)), 0.01, 0.99)
        per, summ = r25_backbones(dev, seeds=(42, 43, 44))
        self.assertEqual(per["seed"].tolist(), [42, 43, 44])
        self.assertGreater(summ["mean_seed_AUROC_UNI"], summ["mean_seed_AUROC_Dense"])


if __name__ == "__main__":
    unittest.main()
