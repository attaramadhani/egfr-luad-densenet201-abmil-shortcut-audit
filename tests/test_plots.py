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

            res = plot_fig3_revised(csv_path, out_png)
            self.assertTrue(res.exists())
            self.assertGreater(res.stat().st_size, 10000)

            out_nested = Path(tmp) / "Fig3_with_nested.png"
            res2 = plot_fig3_revised(csv_path, out_nested, nested_cv_auc=0.695)
            self.assertTrue(res2.exists())
            self.assertGreater(res2.stat().st_size, 10000)


if __name__ == "__main__":
    unittest.main()
