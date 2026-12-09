"""Buat zip_index.csv (daftar path relatif ZIP patch) untuk mode "fitur saja" di RunPod.

ZIP patch hasil Macenko berukuran ratusan GB dan TIDAK perlu disalin ke RunPod: training,
inferensi, nested CV, fixed-K, dan region removal hanya membaca fitur .pt. Tetapi katalog
(load_catalog) dan validasi fitur (read_feature) tetap butuh NAMA zip per kasus.

Cara pakai (pilih salah satu):
  # 1) dari daftar rclone (tanpa mengunduh zip):
  rclone lsf -R --files-only --include "*.zip" "gdrive:TCGA-LUAD-WSI/Patches_Macenko_paper" > zips.txt
  python scripts/make_zip_index.py --from-list zips.txt --out /workspace/data/TCGA-LUAD-WSI/Patches_Macenko_paper/zip_index.csv
  # 2) dari folder yang berisi zip (mis. di Colab dengan Drive ter-mount):
  python scripts/make_zip_index.py --from-dir "/content/drive/MyDrive/TCGA-LUAD-WSI/Patches_Macenko_paper" --out zip_index.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--from-list", help="file teks berisi path relatif zip, satu per baris")
    g.add_argument("--from-dir", help="folder Patches_Macenko* yang berisi train/ dan test/")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.from_list:
        rels = [ln.strip().replace("\\", "/").lstrip("/") for ln in open(a.from_list, encoding="utf-8") if ln.strip()]
    else:
        root = Path(a.from_dir)
        rels = [p.relative_to(root).as_posix() for p in root.rglob("*.zip")]
    rels = sorted(r for r in rels if r.lower().endswith(".zip") and r.split("/")[0].lower() in ("train", "test"))
    n_tr = sum(r.lower().startswith("train/") for r in rels)
    print(f"{len(rels)} zip (train {n_tr}, test {len(rels) - n_tr}). Harapan: 200 (160/40).")
    if len(rels) != 200:
        print("PERINGATAN: jumlah zip bukan 200. Periksa folder sumber sebelum lanjut.")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"rel": rels}).to_csv(a.out, index=False)
    print("Tersimpan:", a.out)


if __name__ == "__main__":
    main()
