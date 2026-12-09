"""Optional Colab/Drive utility to verify Macenko 10-slide reference reconstruction (P2).

Re-runs the exact medoid selection (seed=42, 10 train slides x 10 patches) from
physical patch ZIPs (e.g. Patches/train/*.zip if available) and checks whether
the resulting (HE, maxC) match manifests/reference_params.npz within 1e-6.
If identical, writes manifests/macenko_reference.csv; otherwise reports mismatch
(in which case manifests/reference_params.npz + Opsi A limitation is used).
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.io_utils import cid_of, decode_png

IO, ALPHA, BETA = 255.0, 1, 0.15
STAIN_MAX_PCT = 99
MIN_TISSUE_PIXELS = 500
MIN_STAIN_PIXELS = 50
IMG_EXT = {".png", ".jpg", ".jpeg"}


def to_od(pix: np.ndarray) -> np.ndarray:
    I = np.clip(pix.astype(np.float64), 1.0, 255.0) / IO
    return -np.log10(I)


def stain_pseudo_max(C: np.ndarray, tissue: np.ndarray) -> np.ndarray:
    majority = np.argmax(C, axis=0)
    out = np.empty(C.shape[0])
    for k in range(C.shape[0]):
        vals = C[k, tissue & (majority == k)]
        if vals.size < MIN_STAIN_PIXELS:
            raise ValueError(f"piksel mayoritas stain {k} terlalu sedikit ({vals.size})")
        out[k] = np.percentile(vals, STAIN_MAX_PCT)
    return out


def macenko_fit(pix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    OD = to_od(pix)
    tissue = ~np.any(OD < BETA, axis=1)
    ODhat = OD[tissue]
    if ODhat.shape[0] < MIN_TISSUE_PIXELS:
        raise ValueError("piksel jaringan terlalu sedikit")
    _, _, Vt = np.linalg.svd(ODhat, full_matrices=False)
    plane = Vt[:2].T.copy()
    if plane[:, 0].sum() < 0:
        plane[:, 0] = -plane[:, 0]
    proj = ODhat @ plane
    proj = proj / np.maximum(np.linalg.norm(proj, axis=1, keepdims=True), 1e-12)
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    lo, hi = np.percentile(phi, [ALPHA, 100 - ALPHA])
    v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
    v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
    HE = np.stack([v1, v2], axis=1) if v1[0] > v2[0] else np.stack([v2, v1], axis=1)
    C = np.linalg.pinv(HE) @ OD.T
    maxC = stain_pseudo_max(C, tissue)
    return HE, maxC


def main():
    ap = argparse.ArgumentParser(description="Verify Macenko 10-slide reference reconstruction against reference_params.npz")
    ap.add_argument("--patches_train_dir", required=True, help="Folder containing unnormalized train/*.zip patches")
    ap.add_argument("--ref_npz", default="manifests/reference_params.npz")
    ap.add_argument("--out_csv", default="manifests/macenko_reference.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ref_slides", type=int, default=10)
    ap.add_argument("--ref_patches", type=int, default=10)
    args = ap.parse_args()

    train_zips = sorted(Path(args.patches_train_dir).rglob("*.zip"))
    if not train_zips:
        raise SystemExit(f"Tidak ada .zip di {args.patches_train_dir}")

    rng = np.random.default_rng(args.seed)
    picked = [train_zips[i] for i in rng.permutation(len(train_zips))[: args.ref_slides]]

    fits, meta_rows = [], []
    for order_idx, zp in enumerate(picked):
        with zipfile.ZipFile(zp) as zf:
            names = sorted(n for n in zf.namelist() if Path(n).suffix.lower() in IMG_EXT)
            chosen = rng.permutation(len(names))[: args.ref_patches]
            for j in chosen:
                im = decode_png(zf.read(names[j]))
                try:
                    he, mc = macenko_fit(im.reshape(-1, 3))
                except ValueError:
                    continue
                fits.append((he, mc))
                meta_rows.append(
                    {
                        "slide_order": order_idx,
                        "patient_id": cid_of(zp.name) or zp.stem,
                        "zip_name": zp.name,
                        "patch_name": names[j],
                    }
                )

    max_cs = np.array([f[1] for f in fits])
    feat = np.hstack([np.array([f[0].ravel() for f in fits]), max_cs / np.median(max_cs, axis=0)])
    best = int(np.argmin(np.linalg.norm(feat - np.median(feat, axis=0), axis=1)))
    he_rec, mc_rec = fits[best]

    ref = np.load(args.ref_npz, allow_pickle=True)
    he_diff = float(np.max(np.abs(he_rec - ref["HE"])))
    mc_diff = float(np.max(np.abs(mc_rec - ref["maxC"])))
    identical = bool(np.allclose(he_rec, ref["HE"], atol=1e-6) and np.allclose(mc_rec, ref["maxC"], atol=1e-6))
    print(f"Medoid match: {identical} | max|dHE|={he_diff:.2e} | max|dmaxC|={mc_diff:.2e} | medoid={meta_rows[best]}")

    if identical:
        df = pd.DataFrame(meta_rows).drop_duplicates("patient_id").reset_index(drop=True)
        df["is_medoid_slide"] = df["patient_id"] == meta_rows[best]["patient_id"]
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.out_csv, index=False)
        print("Identik! Tersimpan ke:", args.out_csv)
    else:
        print("Tidak identik dengan reference_params.npz (gunakan manifests/reference_params.npz + catatan keterbatasan Opsi A).")


if __name__ == "__main__":
    main()
