"""Preprocessing catalogue, ZIP patch scanner, and patient-level split builder (Sel 4–6)."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .io_utils import atomic_json, cid_of, config_to_runtime_args, fail, fetch_patch, lab_of, load_config, log

ZIP_SUBDIR_DEFAULT = "Patches_Macenko"
ZIP_SUBDIR_ALT = "Patches_Macenko_paper"
VALID_SPLITS = {"train", "test"}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
EXCL_RE = re.compile(r"thumb|mask|overlay|reference|referensi|visual", re.I)
EXPECTED_ALL = (200, 50)
EXPECTED_TEST = (40, 10)
FORMAT_VER = 2


def make_paths(cfg: dict | None = None, data_root: str | None = None,
               work_dir: str | None = None, zip_subdir: str | None = None) -> dict:
    if cfg is None:
        cfg = load_config()
    A = config_to_runtime_args(cfg, data_root=data_root, work_dir=work_dir)
    if zip_subdir:
        A.zip_subdir = zip_subdir

    def _sub_in(root):
        names = [A.zip_subdir] if A.zip_subdir else [ZIP_SUBDIR_DEFAULT, ZIP_SUBDIR_ALT]
        return next((n for n in names if os.path.isdir(os.path.join(root, n))), None)

    dr = A.data_root
    if not dr:
        base = "/content/drive/MyDrive"
        if not os.path.isdir(base):
            fail("paths.data_root kosong dan Google Drive Colab tidak ter-mount. Di RunPod isi paths.data_root "
                 "di config.yaml (mis. /workspace/data/TCGA-LUAD-WSI).")
        cands = [base] + [os.path.join(base, x) for x in sorted(os.listdir(base))]
        found = [c for c in cands if _sub_in(c)]
        if not found:
            fail(f"Folder '{ZIP_SUBDIR_DEFAULT}' / '{ZIP_SUBDIR_ALT}' tidak ditemukan di MyDrive.")
        dr = found[0]
    sub = _sub_in(dr)
    if sub is None:
        fail(f"Subfolder hasil Macenko tidak ada di {dr}.")
    if "sample" in sub.lower() or "orig" in sub.lower():
        fail(f"Folder '{sub}' tampak seperti sampel patch ASLI (bukan hasil Macenko penuh).")

    zip_dir = os.path.join(dr, sub)
    work = A.work_dir
    if os.path.abspath(work).startswith(os.path.abspath(dr) + os.sep):
        fail("--work-dir tidak boleh berada di dalam folder data induk.")

    prec = "fp32" if A.fp32 else "amp16"
    cap_tag = "all"
    paths = {
        "A": A,
        "cfg": cfg,
        "SEED": int(cfg.get("seed", 42)),
        "DATA_ROOT": dr,
        "ZIP_DIR": zip_dir,
        "WORK": work,
        "CAP_TAG": cap_tag,
        "PREC": prec,
        "DIR_SPLIT": work,
        "DIR_PATCHLIST": f"{work}/selection_{cap_tag}",
        "DIR_FEAT": work,
        "DIR_FEATFILES": f"{work}/features_{cap_tag}_{prec}",
        "DIR_FEATFILES_UNI": f"{work}/features_all_uni_{prec}",
        "DIR_CV": f"{work}/03_hasil_cross_validation",
        "DIR_HOLD": f"{work}/04_hasil_holdout_dan_efisiensi",
        "DIR_REV": f"{work}/05_analisis_tambahan_revisi1",
    }
    for k in ("WORK", "DIR_PATCHLIST", "DIR_FEATFILES", "DIR_CV", "DIR_HOLD"):
        os.makedirs(paths[k], exist_ok=True)
    log(f"DATA_ROOT={dr} | WORK={work} | patch=SEMUA (tanpa cap) | presisi={prec}")
    return paths


def list_zip_rel_paths(paths: dict) -> list[str]:
    """Daftar path relatif ZIP patch (mis. ``train/Mutant/TCGA-XX-XXXX.zip``) terhadap ZIP_DIR.

    Urutan sumber:
    1. ZIP fisik di ZIP_DIR (seperti di Colab/Drive lama).
    2. ``zip_index.csv`` (kolom ``rel``) di ZIP_DIR atau path ``paths.zip_index_csv`` di config.
       Ini *mode fitur saja* untuk RunPod: ZIP patch (ratusan GB) tidak perlu disalin,
       karena training/inferensi hanya membaca fitur ``.pt``. Nama ZIP tetap dibutuhkan
       karena tersimpan di metadata setiap berkas fitur (dicek oleh ``read_feature``).
    3. Field ``zip`` di cache seleksi ``selection_all/*.json.gz`` (dibuat Tahap 1 lama).
    """
    zip_dir = paths["ZIP_DIR"]
    rels = sorted(zp.relative_to(zip_dir).as_posix() for zp in Path(zip_dir).rglob("*.zip"))
    if rels:
        return rels
    cfg_idx = (paths.get("cfg") or {}).get("paths", {}).get("zip_index_csv") or ""
    for idx in [cfg_idx, f"{zip_dir}/zip_index.csv"]:
        if idx and os.path.exists(idx):
            df = pd.read_csv(idx)
            if "rel" not in df.columns:
                fail(f"{idx} harus punya kolom 'rel' (path relatif zip terhadap folder Patches_Macenko*).")
            rels = sorted(df.rel.astype(str).str.replace("\\", "/", regex=False).str.lstrip("/"))
            log(f"Mode fitur saja: daftar {len(rels)} ZIP dibaca dari {idx} (ZIP fisik tidak ada).")
            return rels
    sel_dir = paths.get("DIR_PATCHLIST")
    if sel_dir and os.path.isdir(sel_dir):
        rels = []
        for gz in sorted(Path(sel_dir).glob("*.json.gz")):
            with gzip.open(gz, "rt") as f:
                rels.append(json.load(f)["zip"])
        if rels:
            log(f"Mode fitur saja: daftar {len(rels)} ZIP dibaca dari cache seleksi {sel_dir}.")
            return sorted(rels)
    fail(f"Tidak ada ZIP patch di {zip_dir}, tidak ada zip_index.csv, dan cache selection_all kosong. "
         "Buat zip_index.csv dengan scripts/make_zip_index.py.")


def load_catalog(paths: dict):
    zip_dir = paths["ZIP_DIR"]
    A = paths["A"]
    sp = f"{zip_dir}/macenko_summary.csv"
    if not os.path.exists(sp):
        fail(f"{sp} tidak ada.")
    S = pd.read_csv(sp)
    miss = {"slide", "patches_in", "dropped", "label", "split", "status", "time_sec"} - set(S.columns)
    if miss:
        fail(f"Kolom summary hilang: {sorted(miss)}")
    S["case_id"] = S.slide.map(cid_of)
    if S.case_id.isna().any() or not S.case_id.is_unique:
        fail("case_id di summary tidak terbaca/ganda (proposal: 1 WSI per case).")
    if not (S.status == "OK").all():
        fail(f"Ada WSI berstatus bukan OK di summary: {S[S.status != 'OK'].slide.tolist()[:3]}")
    S["y"] = S.label.map(lab_of)
    if S.y.isna().any():
        fail("Ada label di summary yang tidak dikenali (harus Mutant / Wildtype).")
    S["y"] = S.y.astype(int)
    S["split"] = S.split.astype(str).str.lower()
    bad_split = sorted(set(S.split) - VALID_SPLITS)
    if bad_split:
        fail(f"Kolom split di summary hanya boleh 'train'/'test'; ditemukan: {bad_split}")

    zip_of = {}
    for rel in list_zip_rel_paths(paths):
        cid = cid_of(rel) or Path(rel).stem
        if cid in zip_of:
            fail(f"Case {cid} punya lebih dari satu zip:\n  {zip_of[cid]}\n  {rel}")
        zip_of[cid] = rel
    if set(zip_of) != set(S.case_id):
        fail("Daftar zip tidak sama dengan summary.")
    for r in S.itertuples():
        parts = zip_of[r.case_id].split("/")
        if len(parts) < 3:
            fail(f"Struktur folder tak terduga: {zip_of[r.case_id]}")
        if parts[0].lower() != r.split:
            fail(f"Split folder ({parts[0]}) != summary ({r.split}) untuk {r.case_id}")
        if lab_of(parts[1]) != r.y:
            fail(f"Label folder ({parts[1]}) != summary ({r.label}) untuk {r.case_id}")

    n, nm = len(S), int(S.y.sum())
    log(f"Katalog: {n} WSI, Mutant {nm}, Wild Type {n - nm} | split: {S.split.value_counts().to_dict()}")
    if not A.skip_count_check:
        if (n, nm) != EXPECTED_ALL:
            fail(f"Terbaca {n} case ({nm} Mutant); proposal: {EXPECTED_ALL}.")
        t = S[S.split == "test"]
        if (len(t), int(t.y.sum())) != EXPECTED_TEST:
            fail(f"Hold-out terbaca {len(t)} case ({int(t.y.sum())} Mutant); harapan {EXPECTED_TEST}.")
    return S.sort_values("case_id").reset_index(drop=True), zip_of


def build_splits(cat: pd.DataFrame, paths: dict) -> dict:
    seed = paths["SEED"]
    dir_split = paths["DIR_SPLIT"]
    test = sorted(cat.case_id[cat.split == "test"])
    dev = sorted(cat.case_id[cat.split == "train"])
    y = dict(zip(cat.case_id, cat.y))
    dev_y = np.array([y[c] for c in dev])
    dev_a = np.array(dev)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [{"train": dev_a[tr].tolist(), "val": dev_a[va].tolist()} for tr, va in skf.split(dev_a, dev_y)]
    new = {"source": "folder train/test praproses bersama", "test": test, "dev": dev, "folds": folds}
    path = f"{dir_split}/splits.json"
    if os.path.exists(path):
        old = json.load(open(path, encoding="utf-8"))
        if old["test"] != test or old["dev"] != dev or old["folds"] != folds:
            fail(f"{path} tidak cocok dengan data/split saat ini.")
    else:
        atomic_json(new, path, indent=1)
        log("Split disimpan ke", path)
    sd, st = set(dev), set(test)
    assert sd.isdisjoint(st) and sd | st == set(cat.case_id)
    seen = []
    for i, f in enumerate(folds, 1):
        tr, va = set(f["train"]), set(f["val"])
        assert tr.isdisjoint(va) and tr | va == sd and not (tr | va) & st
        seen += va
    assert sorted(seen) == sorted(dev)
    return new


def _valid_cache(d, cid, rel, zsize, seed):
    try:
        n = d["n_used"]
        return (
            d.get("fmt") == FORMAT_VER
            and d["case_id"] == cid
            and d["zip"] == rel
            and d["zip_size"] == zsize
            and d["cap"] == "all"
            and d["seed"] == seed
            and len(d["names"]) == len(d["offs"]) == len(d["csz"]) == len(d["ctype"]) == n
            and d["names_hash"] == hashlib.md5("\n".join(d["names"]).encode()).hexdigest()
        )
    except (KeyError, TypeError):
        return False


def scan_wsi(cid: str, rel: str, paths: dict):
    out = f"{paths['DIR_PATCHLIST']}/{cid}.json.gz"
    zpath = f"{paths['ZIP_DIR']}/{rel}"
    seed = paths["SEED"]
    zsize = os.path.getsize(zpath)
    if os.path.exists(out):
        try:
            with gzip.open(out, "rt") as f:
                d = json.load(f)
            if _valid_cache(d, cid, rel, zsize, seed):
                return cid, d["n_total"], d["n_used"], d["n_excl"], d["names_hash"]
        except (OSError, EOFError, ValueError):
            pass
    with zipfile.ZipFile(zpath) as zf:
        allf = [i for i in zf.infolist() if not i.is_dir() and os.path.splitext(i.filename)[1].lower() in IMG_EXT]
    infos = [i for i in allf if not EXCL_RE.search(i.filename)]
    n_excl, n_total = len(allf) - len(infos), len(infos)
    if n_total == 0:
        raise ValueError(f"Tidak ada gambar patch di {rel}")
    infos.sort(key=lambda i: i.header_offset)
    sel = infos
    names = [i.filename for i in sel]
    nhash = hashlib.md5("\n".join(names).encode()).hexdigest()
    fd = os.open(zpath, os.O_RDONLY)
    try:
        for j in np.unique(np.linspace(0, len(sel) - 1, min(12, len(sel))).astype(int)):
            z = sel[int(j)]
            fetch_patch(fd, z.filename, z.header_offset, z.compress_size, z.compress_type)
    finally:
        os.close(fd)
    tmp = out + ".tmp"
    with gzip.open(tmp, "wt") as f:
        json.dump(
            dict(
                fmt=FORMAT_VER,
                case_id=cid,
                zip=rel,
                zip_size=zsize,
                cap="all",
                seed=seed,
                n_total=n_total,
                n_used=len(names),
                n_excl=n_excl,
                names_hash=nhash,
                names=names,
                offs=[int(z.header_offset) for z in sel],
                csz=[int(z.compress_size) for z in sel],
                ctype=[int(z.compress_type) for z in sel],
            ),
            f,
        )
    os.replace(tmp, out)
    return cid, n_total, len(names), n_excl, nhash


def stage_scan(paths: dict):
    cat, zip_of = load_catalog(paths)
    build_splits(cat, paths)
    A = paths["A"]
    log(f"Scan {len(zip_of)} zip ({A.scan_threads} thread) ...")
    t0 = time.time()
    items = sorted(zip_of.items())

    def _safe(item):
        cid, rel = item
        for t in range(3):
            try:
                return scan_wsi(cid, rel, paths)
            except (OSError, zipfile.BadZipFile) as e:
                log(f"  {cid}: gagal baca ({type(e).__name__}: {e}); ulang {t + 1}/3")
                time.sleep(5 * (t + 1))
        fail(f"Gagal membaca {rel}.")

    res = []
    with ThreadPoolExecutor(A.scan_threads) as ex:
        for i, r in enumerate(ex.map(_safe, items), 1):
            res.append(r)
            if i % 20 == 0 or i == len(items):
                log(f"  scan {i}/{len(items)}")
    inv = pd.DataFrame(res, columns=["case_id", "n_total", "n_used", "n_excl", "names_hash"]).sort_values("case_id").reset_index(drop=True)
    chk = inv.merge(cat[["case_id", "patches_in", "dropped"]], on="case_id")
    bad = chk[chk.n_total != chk.patches_in - chk.dropped]
    if len(bad):
        fail(f"{len(bad)} WSI jumlah patch di zip != summary.")
    inv.to_csv(f"{paths['DIR_SPLIT']}/inventaris_patch.csv", index=False)
    log(f"Scan selesai ({time.time() - t0:.0f} dtk). Total patch: {inv.n_total.sum():,}")
    return inv


def load_context(paths: dict) -> dict:
    cat, zip_of = load_catalog(paths)
    splits = build_splits(cat, paths)
    ip = f"{paths['DIR_SPLIT']}/inventaris_patch.csv"
    if not os.path.exists(ip):
        fail("inventaris_patch.csv belum ada. Jalankan dulu stage_scan(paths).")
    inv = pd.read_csv(ip)
    if set(inv.case_id) != set(cat.case_id):
        fail("Inventaris tidak cocok dengan katalog.")
    if not (inv.n_used == inv.n_total).all():
        fail("Inventaris tidak memuat seluruh patch.")
    man = cat.merge(inv, on="case_id").sort_values("case_id").reset_index(drop=True)
    return dict(
        paths=paths,
        cat=cat,
        zip_of=zip_of,
        splits=splits,
        man=man,
        LABEL=dict(zip(man.case_id, man.y)),
        NH=dict(zip(man.case_id, man.names_hash.str[:10])),
        N_USED=dict(zip(man.case_id, man.n_used.astype(int))),
        SPLIT_SIG=hashlib.md5(json.dumps(splits, sort_keys=True).encode()).hexdigest()[:8],
    )


def inspect_macenko_reference(paths: dict) -> dict:
    """Inspect Macenko reference_params.npz (if present on Drive) and reconstruct 10 ref slide IDs."""
    zip_dir = paths["ZIP_DIR"]
    ref_npz = Path(zip_dir) / "reference" / "reference_params.npz"
    train_zips = [r for r in list_zip_rel_paths(paths) if r.lower().startswith("train/")]
    rng = np.random.default_rng(int(paths["cfg"].get("macenko", {}).get("reference_seed", 42)))
    picked = [cid_of(Path(train_zips[i]).name) or Path(train_zips[i]).stem for i in rng.permutation(len(train_zips))[:10]] if train_zips else []
    info = {"ref_npz_exists": ref_npz.exists(), "reconstructed_ref_slides_seed42": picked}
    if ref_npz.exists():
        z = np.load(ref_npz, allow_pickle=True)
        info["npz_keys"] = list(z.keys())
        if "formula" in z:
            info["formula"] = str(z["formula"])
    return info
