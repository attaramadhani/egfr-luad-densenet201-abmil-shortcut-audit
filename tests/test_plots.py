"""Unit tests for P8 Fig. 3 plotting script."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.plots import plot_fig3_revised


class TestPlots(unittest.TestCase):
    def test_plot_fig3_revised_renders_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "R1_6_per_seed_holdout.csv"
            out_png = Path(tmp) / "Fig3_revised.png"
            pd.DataFrame(
                {
                    "seed": ["dense_s42", "dense_s43", "dense_s44", "dense_s45", "dense_s46"],
                    "holdout_AUROC": [0.7133, 0.6900, 0.6200, 0.6800, 0.6667],
                }
            ).to_csv(csv_path, index=False)

            bars = Path(tmp) / "fig3_bars.csv"
            pd.DataFrame({"label": ["CV", "Hold-out\\n(5 seeds)", "Baseline K"], "value": [0.8, None, 0.6],
                          "kind": ["fixed", "five_seed", "fixed"], "verified": [1, 1, 1]}).to_csv(bars, index=False)
            with self.assertRaises(FileNotFoundError):
                plot_fig3_revised(csv_path, out_png, bars_csv=Path(tmp) / "tidak_ada.csv")
            unverified = Path(tmp) / "bars_unverified.csv"
            pd.read_csv(bars).assign(verified=0).to_csv(unverified, index=False)
            with self.assertRaises(ValueError):
                plot_fig3_revised(csv_path, out_png, bars_csv=unverified)
            res = plot_fig3_revised(csv_path, out_png, bars_csv=bars)
            self.assertTrue(res.exists())
            self.assertGreater(res.stat().st_size, 10000)

            out_nested = Path(tmp) / "Fig3_with_nested.png"
            res2 = plot_fig3_revised(csv_path, out_nested, nested_cv_auc=0.695, bars_csv=bars)
            self.assertTrue(res2.exists())
            self.assertGreater(res2.stat().st_size, 10000)


if __name__ == "__main__":
    unittest.main()
