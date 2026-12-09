"""Unit tests for P3 nested CV (including D10/D11 resume) and P11 region removal."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from revision import egfr_revision_training as ert


class _MockModel:
    def __init__(self, weights_by_pid, attn_by_pid):
        self.weights_by_pid = weights_by_pid
        self.attn_by_pid = attn_by_pid


def _install_mock_hooks(seed_offset: int = 0):
    rng = np.random.default_rng(2026 + seed_offset)
    attn_map = {f"P{i:03d}": np.linspace(1.0, 10.0, 20) for i in range(60)}

    def mock_train(train_ids, val_ids, cfg, seed, max_epochs, early_stopping, fixed_epochs=None):
        bias = 0.05 if cfg.get("pooling") == "attention" else 0.0
        probs = {}
        for pid in val_ids:
            idx = int(pid[1:])
            base = 0.72 if idx < 15 else 0.28
            probs[pid] = float(np.clip(base + bias + rng.normal(0, 0.05), 0.01, 0.99))
        m = _MockModel(probs, attn_map)
        ep = int(fixed_epochs) if not early_stopping else 12
        return m, ep, probs

    def mock_predict(model, ids, patch_mask=None):
        out = {}
        for pid in ids:
            idx = int(pid[1:])
            base = 0.75 if idx < 15 else 0.25
            if patch_mask is not None and pid in patch_mask:
                m = patch_mask[pid]
                # Make removing high-attention patches drop Mutant probability sharply
                top_removed = float((~m[15:]).sum()) / 5.0
                base = base - 0.30 * top_removed if idx < 15 else base + 0.05 * top_removed
            out[pid] = float(np.clip(base, 0.01, 0.99))
        return out

    def mock_attn(model, pid):
        return attn_map[pid]

    ert.register_hooks(mock_train, mock_predict, mock_attn)


class TestNestedCVAndRegionRemoval(unittest.TestCase):
    def test_nested_cv_existing_folds_and_resume(self):
        orig_losses, orig_grid, orig_pools = ert.LOSSES, ert.GRID, ert.POOLS
        try:
            ert.LOSSES = ["cw_bce"]
            ert.GRID = [{"hidden": 256, "attn": 128, "dropout": 0.25, "lr": 1e-4}]
            ert.POOLS = ["attention", "mean"]
            _install_mock_hooks()

            dev = pd.DataFrame(
                {
                    "patient_id": [f"P{i:03d}" for i in range(40)],
                    "label": [1] * 10 + [0] * 30,
                    "fold": [i % 2 for i in range(40)],
                }
            )
            # Ensure both classes in each of the 2 folds
            dev.loc[:9, "fold"] = [i % 2 for i in range(10)]
            dev.loc[10:, "fold"] = [i % 2 for i in range(30)]

            with tempfile.TemporaryDirectory() as tmp:
                # Simulate interrupted run: run once, remove fold_1.json & summary, then resume
                summ1 = ert.nested_cv(dev, reduced=True, out_dir=tmp, use_existing_folds=True)
                self.assertTrue((Path(tmp) / "fold_0.json").exists())
                self.assertTrue((Path(tmp) / "fold_1.json").exists())
                oof1 = pd.read_csv(Path(tmp) / "nested_oof_pred.csv")
                self.assertEqual(len(oof1), 40)

                (Path(tmp) / "fold_1.json").unlink()
                (Path(tmp) / "nested_summary.json").unlink()
                summ2 = ert.nested_cv(dev, reduced=True, out_dir=tmp, use_existing_folds=True)
                oof2 = pd.read_csv(Path(tmp) / "nested_oof_pred.csv")
                self.assertAlmostEqual(summ1["nested_pooled_auc"], summ2["nested_pooled_auc"], places=10)
                pd.testing.assert_frame_equal(oof1, oof2)
                self.assertIn("gpu_name", summ2)
                self.assertTrue((Path(tmp) / "nested_history.csv").exists())

                # Verify cross-GPU auto-resume guard refuses mixing different real GPUs
                f0_path = Path(tmp) / "fold_0.json"
                f0 = json.loads(f0_path.read_text(encoding="utf-8"))
                f0["env"] = {"gpu_name": "NVIDIA A100-SXM4-80GB"}
                f0_path.write_text(json.dumps(f0), encoding="utf-8")
                orig_env = ert._runtime_env_meta
                ert._runtime_env_meta = lambda: {"gpu_name": "NVIDIA RTX PRO 6000", "torch_version": "2.8", "cuda_version": "12.8", "cudnn_version": 91002}
                try:
                    with self.assertRaises(RuntimeError):
                        ert.nested_cv(dev, reduced=True, out_dir=tmp, use_existing_folds=True)
                finally:
                    ert._runtime_env_meta = orig_env
        finally:
            ert.LOSSES, ert.GRID, ert.POOLS = orig_losses, orig_grid, orig_pools

    def test_region_removal_outputs(self):
        _install_mock_hooks()
        hold = pd.DataFrame(
            {
                "patient_id": [f"P{i:03d}" for i in range(20)],
                "label": [1] * 10 + [0] * 10,
            }
        )
        # Note: mock_attn expects idx < 60, and P000..P019 have K=20
        K_of = {f"P{i:03d}": 20 for i in range(20)}
        model = _MockModel({}, {})
        with tempfile.TemporaryDirectory() as tmp:
            summ = ert.region_removal(
                model, hold, K_of, fractions=(0.05, 0.25), n_random=3, seed=42, out_dir=tmp
            )
            self.assertTrue((Path(tmp) / "summary.csv").exists())
            self.assertTrue((Path(tmp) / "per_slide.csv").exists())
            self.assertEqual(len(summ), 2)
            self.assertIn("wilcoxon_p", summ.columns)
            # At 25% removal (top 5 patches of 20), top removal shifts predictions more than random
            row25 = summ[summ["fraction"] == 0.25].iloc[0]
            self.assertGreater(row25["median_abs_change_top"], row25["median_abs_change_random"])


if __name__ == "__main__":
    unittest.main()
