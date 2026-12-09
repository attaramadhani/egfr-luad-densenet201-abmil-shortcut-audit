"""Mode 'fitur saja' (RunPod): katalog dibangun dari zip_index.csv tanpa ZIP patch fisik."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io_utils import load_config
from src.preprocessing import list_zip_rel_paths, load_catalog, make_paths


def _fake_data(root: Path):
    pdir = root / "TCGA-LUAD-WSI" / "Patches_Macenko"
    pdir.mkdir(parents=True)
    rows, rels = [], []
    k = 0
    for split, n_mut, n_wt in (("train", 40, 120), ("test", 10, 30)):
        for lab, n in (("Mutant", n_mut), ("Wildtype", n_wt)):
            for _ in range(n):
                cid = f"TCGA-{k // 1000:02d}-{k % 10000:04d}"
                k += 1
                rels.append(f"{split}/{lab}/{cid}-01Z-00-DX1.zip")
                rows.append(dict(slide=f"{cid}-01Z-00-DX1", patches_in=10, dropped=0, label=lab, split=split, status="OK", time_sec=1.0))
    pd.DataFrame(rows).to_csv(pdir / "macenko_summary.csv", index=False)
    pd.DataFrame({"rel": rels}).to_csv(pdir / "zip_index.csv", index=False)
    return pdir


class TestFeatureOnlyMode(unittest.TestCase):
    def test_catalog_from_zip_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _fake_data(root)
            cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
            cfg["paths"]["data_root"] = str(root / "TCGA-LUAD-WSI")
            cfg["paths"]["work_dir"] = str(root / "work")
            paths = make_paths(cfg)
            rels = list_zip_rel_paths(paths)
            self.assertEqual(len(rels), 200)
            cat, zip_of = load_catalog(paths)
            self.assertEqual(len(cat), 200)
            self.assertEqual(int(cat.y.sum()), 50)
            self.assertTrue(all(v.startswith(("train/", "test/")) for v in zip_of.values()))

    def test_missing_everything_fails_clearly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = _fake_data(root)
            (pdir / "zip_index.csv").unlink()
            cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
            cfg["paths"]["data_root"] = str(root / "TCGA-LUAD-WSI")
            cfg["paths"]["work_dir"] = str(root / "work")
            paths = make_paths(cfg)
            with self.assertRaises(RuntimeError):
                list_zip_rel_paths(paths)


if __name__ == "__main__":
    unittest.main()
