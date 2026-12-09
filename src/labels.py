"""Reproducible EGFR labels from cBioPortal + GDC diagnostic slide manifests (P9)."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import StratifiedKFold

CBIOPORTAL_API = "https://www.cbioportal.org/api"
PROFILE = "luad_tcga_pan_can_atlas_2018_mutations"
SAMPLE_LIST = "luad_tcga_pan_can_atlas_2018_sequenced"
GDC_FILES_URL = "https://api.gdc.cancer.gov/files"
GDC_DATA_URL = "https://api.gdc.cancer.gov/data"
HDR = {"Accept": "application/json", "Content-Type": "application/json"}

KELAS_PRIORITY = {"a_sensitising": 3, "b_other_tki": 2, "c_other": 1, "none": 0}


def kelas(row) -> str:
    p = str(row.get("proteinChange") or "")
    t = str(row.get("mutationType") or "")
    pos = row.get("proteinPosStart")
    pos_int = int(pos) if pos is not None and pd.notna(pos) else -1
    if p == "L858R" or (t == "In_Frame_Del" and 729 <= pos_int <= 761):
        return "a_sensitising"
    if p.startswith("G719") or p in ("L861Q", "S768I") or (t == "In_Frame_Ins" and 762 <= pos_int <= 823):
        return "b_other_tki"
    return "c_other"


def fetch_cbioportal_labels(timeout: int = 60) -> tuple[pd.DataFrame, dict]:
    """Fetch sequenced TCGA-LUAD patients (n=566) and EGFR (Entrez 1956) calls (n=70 Mutant)."""
    r_samp = requests.get(f"{CBIOPORTAL_API}/sample-lists/{SAMPLE_LIST}/sample-ids", headers=HDR, timeout=timeout)
    if r_samp.status_code != 200:
        raise RuntimeError(f"cBioPortal sample-ids HTTP {r_samp.status_code}: {r_samp.text[:200]}")
    samples = r_samp.json()
    sequenced_barcodes = sorted({s.rsplit("-", 1)[0].upper() for s in samples})

    r_mut = requests.post(
        f"{CBIOPORTAL_API}/molecular-profiles/{PROFILE}/mutations/fetch?projection=DETAILED",
        json={"sampleListId": SAMPLE_LIST, "entrezGeneIds": [1956]},
        headers=HDR,
        timeout=timeout * 3,
    )
    mut_raw = r_mut.json() if r_mut.status_code == 200 else None
    if not mut_raw:
        ident = [{"molecularProfileId": PROFILE, "sampleId": s} for s in samples]
        r_mut2 = requests.post(
            f"{CBIOPORTAL_API}/mutations/fetch?projection=DETAILED",
            json={"sampleMolecularIdentifiers": ident, "entrezGeneIds": [1956]},
            headers=HDR,
            timeout=timeout * 3,
        )
        if r_mut2.status_code != 200:
            raise RuntimeError(f"cBioPortal mutations HTTP {r_mut2.status_code}")
        mut_raw = r_mut2.json()

    mut = pd.json_normalize(mut_raw)
    if "mutationStatus" in mut.columns:
        mut = mut[~mut["mutationStatus"].astype(str).str.upper().eq("GERMLINE")].copy()

    mut["barcode"] = mut["patientId"].astype(str).str.upper()
    mut["kelas"] = mut.apply(kelas, axis=1)

    grouped = {}
    for barcode, g in mut.groupby("barcode"):
        pcs = sorted({str(x) for x in g["proteinChange"].dropna() if str(x)})
        mts = sorted({str(x) for x in g["mutationType"].dropna() if str(x)})
        top_kelas = max(g["kelas"], key=lambda k: KELAS_PRIORITY.get(k, 0))
        grouped[barcode] = {
            "protein_changes": ";".join(pcs),
            "mutation_types": ";".join(mts),
            "kelas_tertinggi": top_kelas,
        }

    rows = []
    for bc in sequenced_barcodes:
        if bc in grouped:
            rows.append(
                {
                    "barcode": bc,
                    "label": 1,
                    "protein_changes": grouped[bc]["protein_changes"],
                    "mutation_types": grouped[bc]["mutation_types"],
                    "kelas_tertinggi": grouped[bc]["kelas_tertinggi"],
                }
            )
        else:
            rows.append(
                {
                    "barcode": bc,
                    "label": 0,
                    "protein_changes": "",
                    "mutation_types": "",
                    "kelas_tertinggi": "none",
                }
            )
    labels_df = pd.DataFrame(rows)
    n_seq = len(labels_df)
    n_mut = int(labels_df["label"].sum())
    if n_seq != 566 or n_mut != 70:
        raise RuntimeError(f"cBioPortal count mismatch: sequenced={n_seq} (expected 566), mutant={n_mut} (expected 70)")

    meta = {
        "source": "cBioPortal",
        "profile": PROFILE,
        "sample_list": SAMPLE_LIST,
        "access_date": dt.date.today().isoformat(),
        "n_sequenced": n_seq,
        "n_mutant": n_mut,
        "n_wildtype": n_seq - n_mut,
    }
    return labels_df, meta


def fetch_gdc_diagnostic_slides(timeout: int = 60) -> pd.DataFrame:
    """Query GDC API for all TCGA-LUAD Diagnostic Slide images (UUID, file_name, md5, barcode)."""
    filt = {
        "op": "and",
        "content": [
            {"op": "=", "content": {"field": "cases.project.project_id", "value": "TCGA-LUAD"}},
            {"op": "=", "content": {"field": "data_type", "value": "Slide Image"}},
            {"op": "=", "content": {"field": "experimental_strategy", "value": "Diagnostic Slide"}},
        ],
    }
    r = requests.get(
        GDC_FILES_URL,
        params={
            "filters": json.dumps(filt),
            "fields": "file_id,file_name,md5sum,file_size,cases.submitter_id,cases.samples.sample_type",
            "size": 1000,
        },
        timeout=timeout,
    )
    if r.status_code != 200:
        raise RuntimeError(f"GDC files API HTTP {r.status_code}: {r.text[:200]}")
    hits = r.json().get("data", {}).get("hits", [])
    rows = []
    for h in hits:
        cases = h.get("cases") or []
        bc = cases[0].get("submitter_id", "").upper() if cases else ""
        samples = cases[0].get("samples") or [] if cases else []
        st = samples[0].get("sample_type", "") if samples else ""
        rows.append(
            {
                "barcode": bc,
                "slide": str(h.get("file_name", "")).removesuffix(".svs"),
                "file_name": h.get("file_name", ""),
                "gdc_file_uuid": h.get("file_id", ""),
                "md5": h.get("md5sum", ""),
                "file_size": int(h.get("file_size") or 0),
                "sample_type": st,
            }
        )
    return pd.DataFrame(rows)


class _HTTPRangeReader:
    def __init__(self, session: requests.Session, file_id: str, timeout: int = 30):
        self.session = session
        self.url = f"{GDC_DATA_URL}/{file_id}"
        self.timeout = timeout

    def read(self, offset: int, length: int) -> bytes:
        hdr = {"Range": f"bytes={offset}-{offset + length - 1}"}
        r = self.session.get(self.url, headers=hdr, timeout=self.timeout)
        if r.status_code not in (200, 206):
            raise RuntimeError(f"HTTP {r.status_code}")
        return r.content[:length]


def _svs_app_mag_from_gdc(session: requests.Session, file_id: str) -> tuple[int | None, str]:
    """Read SVS TIFF ImageDescription via HTTP Range to extract aperio.AppMag."""
    try:
        rd = _HTTPRangeReader(session, file_id)
        h = rd.read(0, 16)
        if h[:2] == b"II":
            e = "<"
        elif h[:2] == b"MM":
            e = ">"
        else:
            return None, f"non_tiff ({h[:4].hex()})"
        magic = struct.unpack(e + "H", h[2:4])[0]
        if magic == 42:
            off = struct.unpack(e + "I", h[4:8])[0]
            n = struct.unpack(e + "H", rd.read(off, 2))[0]
            esz, cnt_len, val_len, ptr_fmt, hdr = 12, 4, 4, "I", 2
        elif magic == 43:
            off = struct.unpack(e + "Q", h[8:16])[0]
            n = struct.unpack(e + "Q", rd.read(off, 8))[0]
            esz, cnt_len, val_len, ptr_fmt, hdr = 20, 8, 8, "Q", 8
        else:
            return None, f"unknown_magic_{magic}"
        raw = rd.read(off + hdr, n * esz)
        for i in range(n):
            ent = raw[i * esz : (i + 1) * esz]
            if struct.unpack(e + "H", ent[0:2])[0] != 270:
                continue
            count = struct.unpack(e + ("I" if cnt_len == 4 else "Q"), ent[4 : 4 + cnt_len])[0]
            val = ent[4 + cnt_len : 4 + cnt_len + val_len]
            data = val[:count] if count <= val_len else rd.read(struct.unpack(e + ptr_fmt, val)[0], min(count, 65536))
            desc = data.split(b"\x00")[0].decode("latin-1", errors="replace")
            m = re.search(r"AppMag\s*=\s*(\d+)", desc)
            if m:
                return int(m.group(1)), "AppMag"
            m2 = re.search(r"MPP\s*=\s*([\d.]+)", desc)
            if m2:
                return (40 if float(m2.group(1)) < 0.35 else 20), "MPP_inferred"
            return None, "no_AppMag_tag"
        return None, "no_ImageDescription"
    except Exception as exc:
        return None, f"error:{type(exc).__name__}"


def annotate_labels_with_cohort(labels_df: pd.DataFrame, cohort_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add in_cohort (bool) and split ('dev'/'holdout'/'') columns to labels.csv and compute 50-Mutant class breakdown."""
    c = cohort_df.copy()
    c["patient_id"] = c["patient_id"].astype(str).str.upper()
    sp_col = c["split"].astype(str).str.lower().replace({"train": "dev", "test": "holdout"})
    split_map = dict(zip(c["patient_id"], sp_col))
    out = labels_df.copy()
    out["in_cohort"] = out["barcode"].astype(str).str.upper().isin(split_map)
    out["split"] = [split_map.get(str(bc).upper(), "") for bc in out["barcode"]]

    mut50 = out[(out["label"] == 1) & (out["in_cohort"])]
    by_kelas = {k: int(v) for k, v in mut50["kelas_tertinggi"].value_counts().items()}
    by_split = {}
    for sp in ("dev", "holdout"):
        sub = mut50[mut50["split"] == sp]
        by_split[sp] = {k: int(v) for k, v in sub["kelas_tertinggi"].value_counts().items()}
    summary = {"cohort_mutant_by_kelas": by_kelas, "cohort_mutant_by_split_kelas": by_split}
    return out, summary


def build_manifests(cohort_csv: str | Path, out_dir: str | Path = "manifests", check_gdc_mag: bool = True) -> dict:
    """Generate labels.csv, exclusions.csv, and cases.csv from cBioPortal + GDC APIs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    labels_df, meta = fetch_cbioportal_labels()
    cohort = pd.read_csv(cohort_csv)
    labels_df, cohort_stats = annotate_labels_with_cohort(labels_df, cohort)
    labels_df.to_csv(out / "labels.csv", index=False)

    cohort_ids = set(cohort["patient_id"].astype(str).str.upper())
    mut_all = set(labels_df.loc[labels_df["label"] == 1, "barcode"])
    cohort_mut = cohort_ids & mut_all
    if len(cohort_mut) != 50:
        raise RuntimeError(f"Cohort Mutant overlap={len(cohort_mut)} (expected 50)")
    excluded_mut = sorted(mut_all - cohort_ids)

    gdc_df = fetch_gdc_diagnostic_slides()

    # Build cases.csv (200 cohort cases -> GDC UUID & md5)
    case_rows = []
    if "slide" in cohort.columns:
        gdc_by_slide = gdc_df.set_index("slide")
        for r in cohort.itertuples():
            sl = str(r.slide)
            if sl in gdc_by_slide.index:
                row = gdc_by_slide.loc[sl]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                case_rows.append(
                    {
                        "barcode": str(r.patient_id).upper(),
                        "slide": sl,
                        "gdc_file_uuid": row["gdc_file_uuid"],
                        "md5": row["md5"],
                    }
                )
            else:
                case_rows.append({"barcode": str(r.patient_id).upper(), "slide": sl, "gdc_file_uuid": "", "md5": ""})
    else:
        gdc_primary = gdc_df.sort_values(["file_size", "file_name"], ascending=[False, True]).drop_duplicates("barcode")
        gdc_by_bc = gdc_primary.set_index("barcode")
        for r in cohort.itertuples():
            bc = str(r.patient_id).upper()
            if bc in gdc_by_bc.index:
                row = gdc_by_bc.loc[bc]
                case_rows.append(
                    {
                        "barcode": bc,
                        "slide": row["slide"],
                        "gdc_file_uuid": row["gdc_file_uuid"],
                        "md5": row["md5"],
                    }
                )
            else:
                case_rows.append({"barcode": bc, "slide": "", "gdc_file_uuid": "", "md5": ""})
    cases_df = pd.DataFrame(case_rows)
    cases_df.to_csv(out / "cases.csv", index=False)

    # Build exclusions.csv for the 20 excluded Mutant patients
    lbl_map = labels_df.set_index("barcode")
    sess = requests.Session()
    excl_rows = []
    for bc in excluded_mut:
        slides = gdc_df[gdc_df["barcode"] == bc]
        mags = []
        has_40x = False
        if len(slides) > 0 and check_gdc_mag:
            for s in slides.itertuples():
                mag, src = _svs_app_mag_from_gdc(sess, s.gdc_file_uuid)
                mags.append(f"{mag}x({src})" if mag is not None else f"unknown({src})")
                if mag == 40:
                    has_40x = True
        if len(slides) == 0:
            reason = "no_diagnostic_slide_in_gdc"
        elif check_gdc_mag and not has_40x:
            reason = f"no_40x_diagnostic_slide ({';'.join(mags)})"
        elif check_gdc_mag and has_40x:
            reason = "has_40x_slide_excluded_in_upstream_qc_or_selection"
        else:
            reason = "diagnostic_slide_present_mag_unchecked"

        excl_rows.append(
            {
                "barcode": bc,
                "protein_changes": lbl_map.loc[bc, "protein_changes"],
                "kelas_tertinggi": lbl_map.loc[bc, "kelas_tertinggi"],
                "n_gdc_dx_slides": int(len(slides)),
                "has_40x_dx_slide": bool(has_40x) if check_gdc_mag else None,
                "app_mag_checked": ";".join(mags),
                "exclusion_reason": reason,
            }
        )
    excl_df = pd.DataFrame(excl_rows)
    excl_df.to_csv(out / "exclusions.csv", index=False)

    meta["n_cohort_cases"] = int(len(cohort))
    meta["n_cohort_mutant"] = int(len(cohort_mut))
    meta["n_excluded_mutant"] = int(len(excl_df))
    meta.update(cohort_stats)
    with open(out / "labels_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta


def bootstrap_patients_csv(cohort_source: str, out_csv: str | Path, seed: int = 42) -> pd.DataFrame:
    """Build manifests/patients.csv (patient_id, label, split, fold, K) from cohort_200_wsi.csv."""
    c = pd.read_csv(cohort_source)
    c["patient_id"] = c["patient_id"].astype(str).str.upper()
    c["label_int"] = c["label"].map({"Mutant": 1, "Wildtype": 0, 1: 1, 0: 0}).astype(int)
    c["split_norm"] = c["split"].map({"train": "dev", "dev": "dev", "test": "holdout", "holdout": "holdout"})

    dev = c[c["split_norm"] == "dev"].sort_values("patient_id").reset_index(drop=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_of = {}
    for f_idx, (_, va) in enumerate(skf.split(dev["patient_id"].values, dev["label_int"].values)):
        for pid in dev.iloc[va]["patient_id"].values:
            fold_of[pid] = f_idx

    out_df = pd.DataFrame(
        {
            "patient_id": c["patient_id"],
            "label": c["label_int"],
            "split": c["split_norm"],
            "fold": [fold_of[p] if s == "dev" else "" for p, s in zip(c["patient_id"], c["split_norm"])],
            "K": c["n_patches"].astype(int),
        }
    ).sort_values("patient_id").reset_index(drop=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    return out_df


def main():
    ap = argparse.ArgumentParser(description="Build reproducible EGFR labels and manifests from cBioPortal + GDC (P9)")
    ap.add_argument("--cohort_csv", required=True, help="Path to patients.csv or cohort_200_wsi.csv")
    ap.add_argument("--out_dir", default="manifests")
    ap.add_argument("--skip_gdc_mag", action="store_true")
    ap.add_argument("--annotate_existing", action="store_true",
                    help="Enrich existing labels.csv & labels_metadata.json with in_cohort/split without hitting APIs")
    args = ap.parse_args()
    out = Path(args.out_dir)
    if args.annotate_existing:
        lbl = pd.read_csv(out / "labels.csv")
        coh = pd.read_csv(args.cohort_csv)
        lbl_out, stats = annotate_labels_with_cohort(lbl, coh)
        lbl_out.to_csv(out / "labels.csv", index=False)
        meta_path = out / "labels_metadata.json"
        meta = json.load(open(meta_path, encoding="utf-8")) if meta_path.exists() else {}
        meta.update(stats)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        print(json.dumps(meta, indent=1))
        return
    meta = build_manifests(args.cohort_csv, out_dir=args.out_dir, check_gdc_mag=not args.skip_gdc_mag)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
