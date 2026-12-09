"""Satu pintu untuk semua tahap GPU/CPU revisi IJIES 20267960 di RunPod.

Alur Opsi 1 (Arahan Dr. Wahyudi Setiawan, 10 Desember 2026):
- Jangkar Fase 1: checkpoints/colab_original/final_model_7e86caa80d12.pt & results/colab_original/
- Training baru RunPod (det_check, p5, p3, export_uni) dijalankan dalam mode deterministik penuh.

Jalankan dari root repo, SATU tahap per proses (supaya fitur DenseNet dan UNI tidak
pernah dimuat bersamaan):

    python scripts/run_stage.py --stage stats         # Langkah 1 (CPU): statistik artefak Colab -> ringkasan.txt
    python scripts/run_stage.py --stage env           # Cek lingkungan PyTorch/CUDA/cuDNN & 525.058 param
    python scripts/run_stage.py --stage det_check     # Langkah 2: latih seed 42 dua kali (wajib identik 0.0)
    python scripts/run_stage.py --stage p5            # Langkah 3: model fold 42-44 (deterministik) + fixed-K
    python scripts/run_stage.py --stage p11           # Langkah 4: region removal pakai final_model_7e86caa80d12.pt
    python scripts/run_stage.py --stage p3_smoke      # Prasyarat sebelum p3 penuh
    nohup python scripts/run_stage.py --stage p3 > hasil_revisi/logs/p3.out 2>&1 &   # Langkah 5: nested CV 31 cfg
    python scripts/run_stage.py --stage export_uni    # Langkah 6: P10 UNI OOF & 5-seed deterministik

Setiap tahap menulis status ke hasil_revisi/stage_status.json.
"""
from __future__ import annotations

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.io_utils import load_config, log, write_software_versions  # noqa: E402

OUT = ROOT / "hasil_revisi"
STATUS = OUT / "stage_status.json"
COLAB_MODEL = ROOT / "checkpoints/colab_original/final_model_7e86caa80d12.pt"
COLAB_RESULT = ROOT / "checkpoints/colab_original/final_result_7e86caa80d12.json"
COLAB_RESULTS_DIR = ROOT / "results/colab_original"


def _status(stage: str, ok: bool, **info):
    OUT.mkdir(parents=True, exist_ok=True)
    st = json.load(open(STATUS, encoding="utf-8")) if STATUS.exists() else {}
    st[stage] = dict(ok=bool(ok), time=time.strftime("%Y-%m-%d %H:%M:%S"), **info)
    json.dump(st, open(STATUS, "w", encoding="utf-8"), indent=1, default=float)


def _require(stage: str):
    st = json.load(open(STATUS, encoding="utf-8")) if STATUS.exists() else {}
    if not st.get(stage, {}).get("ok"):
        raise SystemExit(f"ERROR: tahap '{stage}' belum lulus. Jalankan dulu: python scripts/run_stage.py --stage {stage}")


def _context(cfg):
    from src.preprocessing import load_context, make_paths

    paths = make_paths(cfg)
    return load_context(paths)


def _best(X):
    _, _, _, best_key, best_cfg, _ = X.run_all(train_missing=False)
    return best_key, best_cfg


def _anchor_best_cfg(cfg) -> dict:
    if COLAB_RESULT.exists():
        return json.load(open(COLAB_RESULT, encoding="utf-8"))["config"]
    gate_json = OUT / "gate_check.json"
    if gate_json.exists():
        return json.load(open(gate_json, encoding="utf-8"))["best_cfg"]
    return dict(
        hidden=cfg["abmil"]["hidden"],
        attn=cfg["abmil"]["attn"],
        dropout=cfg["abmil"]["dropout"],
        lr=cfg["optim"]["lr"],
        wd=cfg["optim"]["weight_decay"],
        pooling=cfg["abmil"]["pooling"],
        loss=cfg["abmil"]["loss"],
        gamma=2.0,
        alpha="none",
    )


def _load_final(X, cfg_model, ckpt):
    import torch

    from src.abmil import MILNet

    m = MILNet(X.IN_DIM, cfg_model["hidden"], cfg_model["attn"], cfg_model["dropout"], cfg_model["pooling"]).to(X.dev)
    m.load_state_dict(torch.load(ckpt, map_location=X.dev, weights_only=True))
    return m.eval()


def _env_meta() -> dict:
    import torch

    has_cuda = torch.cuda.is_available()
    return {
        "gpu_name": torch.cuda.get_device_name(0) if has_cuda else "cpu",
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cudnn_version": torch.backends.cudnn.version() if has_cuda else None,
    }


def _verify_det_store_gpu(det_store: Path, env: dict):
    """Ensure all fold checkpoints in a deterministic block come from the SAME GPU type."""
    det_store.mkdir(parents=True, exist_ok=True)
    meta_file = det_store / "gpu_env.json"
    if meta_file.exists():
        prev = json.load(open(meta_file, encoding="utf-8"))
        if prev.get("gpu_name") != env.get("gpu_name"):
            raise SystemExit(
                f"STOP: model_store deterministik '{det_store}' dibuat di GPU '{prev.get('gpu_name')}', "
                f"tidak boleh dicampur dengan '{env.get('gpu_name')}'. Hapus '{det_store}' dan ulang blok dari awal."
            )
    else:
        json.dump(env, open(meta_file, "w", encoding="utf-8"), indent=2)


def _stamp_csv(csv_path: Path, env: dict):
    df = pd.read_csv(csv_path)
    for k in ("gpu_name", "torch_version", "cuda_version", "cudnn_version"):
        df[k] = env.get(k)
    df.to_csv(csv_path, index=False)


# --------------------------------------------------------------------------- stages
def stage_env(cfg):
    import psutil
    import torch

    from src.abmil import MILNet, count_parameters
    from src.train import enable_determinism

    enable_determinism(cfg.get("seed", 42))
    v = write_software_versions(OUT / "software_versions.json")
    v["cuda"] = torch.version.cuda
    v["cudnn"] = torch.backends.cudnn.version()
    json.dump(v, open(OUT / "software_versions.json", "w", encoding="utf-8"), indent=1, default=str)

    repro_path = OUT / "reproducibility.json"
    if repro_path.exists():
        repro = json.load(open(repro_path, encoding="utf-8"))
        repro.setdefault("environment", {})
        repro["environment"]["cuda"] = v["cuda"]
        repro["environment"]["cudnn"] = v["cudnn"]
        repro["environment"].pop("cudnn_note", None)
        json.dump(repro, open(repro_path, "w", encoding="utf-8"), indent=2)

    n = count_parameters(MILNet(cfg["encoder"]["in_dim"], cfg["abmil"]["hidden"], cfg["abmil"]["attn"], cfg["abmil"]["dropout"]))
    info = dict(versions=v, n_params=n, cuda=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                vram_gb=torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0,
                ram_gb=psutil.virtual_memory().total / 2**30, host=platform.node(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"))
    log(json.dumps(info, indent=1, default=str))
    ok = n == cfg["gate"]["n_params"] and info["cuda"]
    _status("env", ok, **info)
    if not ok:
        raise SystemExit(f"ERROR: parameter {n} != {cfg['gate']['n_params']} atau CUDA tidak aktif.")


def stage_det_check(cfg):
    """Langkah 2: latih seed 42 dua kali berturut-turut di RunPod mode deterministik. Keduanya wajib identik."""
    import torch
    from src.evaluate import auc_safe
    from src.train import Exp

    _require("env")
    X = Exp(_context(cfg))
    best_cfg = _anchor_best_cfg(cfg)
    ep = int(cfg["optim"]["final_epochs"])
    seed = int(cfg["seed"])
    test_ids = list(X.splits["test"])

    m1, _, _ = X.train_model(best_cfg, X.splits["dev"], None, fixed_epochs=ep, seed=seed)
    sd1 = {k: v.detach().cpu().clone() for k, v in m1.state_dict().items()}
    y1, p1 = X.predict(m1, test_ids)

    m2, _, _ = X.train_model(best_cfg, X.splits["dev"], None, fixed_epochs=ep, seed=seed)
    sd2 = {k: v.detach().cpu().clone() for k, v in m2.state_dict().items()}
    y2, p2 = X.predict(m2, test_ids)

    max_w_diff = float(max((sd1[k].float() - sd2[k].float()).abs().max().item() for k in sd1))
    max_p_diff = float(np.max(np.abs(p1 - p2)))
    ok = (max_w_diff == 0.0 and max_p_diff == 0.0)
    res = dict(
        seed=seed,
        epochs=ep,
        gpu=X.gpu,
        pytorch=torch.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
        allow_tf32_cudnn=torch.backends.cudnn.allow_tf32,
        holdout_auc_run1=float(auc_safe(y1, p1)),
        holdout_auc_run2=float(auc_safe(y2, p2)),
        max_weight_diff=max_w_diff,
        max_pred_diff=max_p_diff,
        identical=ok,
    )
    json.dump(res, open(OUT / "determinism_check.json", "w", encoding="utf-8"), indent=2)
    log(json.dumps(res, indent=2))
    _status("det_check", ok, **res)
    if not ok:
        raise SystemExit(f"STOP: Uji determinisme GAGAL (max_w_diff={max_w_diff}, max_p_diff={max_p_diff}).")
    log("UJI DETERMINISME LULUS (run 1 dan run 2 identik persis: diff = 0.0).")


def stage_gate(cfg):
    """Opsional/historis: verifikasi ulang hold-out & OOF seed 42 langsung dari awal."""
    from src.evaluate import auc_safe, boot_ci, check_no_ties, perm_test_auc
    from src.preprocessing import inspect_macenko_reference
    from src.train import Exp, _merge_col, export_cv_table, export_final_models, export_patients_csv, train_fold_models

    _require("env")
    C = _context(cfg)
    json.dump(inspect_macenko_reference(C["paths"]), open(OUT / "macenko_reference_info.json", "w", encoding="utf-8"), indent=1, default=str)
    X = Exp(C)
    best_key, best_cfg = _best(X)
    ep = int(cfg["optim"]["final_epochs"])
    pat = export_patients_csv(X)
    export_cv_table(X)
    _, oof = train_fold_models(X, best_cfg, 42, save_dir=cfg["paths"]["model_store"])
    _merge_col(ROOT / "results/oof_pred.csv", list(oof), "dense_s42", list(oof.values()))
    export_final_models(X, best_cfg, [42], "dense", ep)

    oof_df = pd.read_csv("results/oof_pred.csv").merge(pat, on="patient_id")
    ho = pd.read_csv("results/holdout_pred.csv").merge(pat, on="patient_id")
    a_oof = auc_safe(oof_df.label, oof_df.dense_s42)
    a_ho, p_perm = perm_test_auc(ho.label, ho.dense_s42, B=cfg["revision"]["perm_B"], seed=cfg["seed"])
    lo, hi, _ = boot_ci(auc_safe, ho.label, ho.dense_s42, n=cfg["revision"]["boot_n"], seed=cfg["seed"])
    no_ties, n_uniq, _ = check_no_ties(ho.dense_s42)

    g = cfg["gate"]
    res = dict(best_key=best_key, best_cfg=best_cfg, cv_foldwise_mean=X.CV[best_key]["mean_auc"], cv_foldwise_sd=X.CV[best_key]["std_auc"],
               oof_auc_s42=a_oof, holdout_auc_s42=a_ho, holdout_ci95=[lo, hi], perm_p_two_sided=p_perm,
               no_ties=no_ties, n_unique_holdout=n_uniq)
    ok = (abs(a_ho - g["holdout_auc_s42"]) <= g["tol"] and abs(a_oof - g["oof_auc_s42"]) <= g["tol"] and no_ties)
    json.dump(res, open(OUT / "gate_check.json", "w", encoding="utf-8"), indent=1, default=float)
    log(json.dumps(res, indent=1, default=float))
    _status("gate", ok, **{k: res[k] for k in ("oof_auc_s42", "holdout_auc_s42", "perm_p_two_sided", "no_ties")})


def stage_export_dense(cfg):
    from src.train import Exp, export_final_models

    _require("det_check")
    X = Exp(_context(cfg))
    _, best_cfg = _best(X)
    seeds = [s for s in cfg["revision"]["five_seeds"] if s != 42]
    export_final_models(X, best_cfg, seeds, "dense", int(cfg["optim"]["final_epochs"]))
    _status("export_dense", True, seeds=seeds)


def stage_export_uni(cfg):
    """Langkah 6 (P10): UNI 5-fold OOF (seed & fold sama dengan P5) + 5-seed hold-out deterministik."""
    import torch
    from src.evaluate import auc_safe, delong_paired
    from src.train import ExpUNI, _merge_col, train_fold_models

    _require("det_check")
    _require("p5")
    best_cfg = _anchor_best_cfg(cfg)
    Xu = ExpUNI(_context(cfg))
    env = _env_meta()
    det_store = Path(cfg["paths"]["model_store"]) / "deterministic"
    _verify_det_store_gpu(det_store, env)

    uni_oof_path = ROOT / "results/uni_oof_pred.csv"
    if uni_oof_path.exists():
        uni_oof_path.unlink()
    seeds = list(cfg["revision"]["fixed_k_seeds"])
    for s in seeds:
        _, oof = train_fold_models(Xu, best_cfg, s, save_dir=det_store)
        _merge_col(uni_oof_path, list(oof), f"uni_s{s}", list(oof.values()))
    _stamp_csv(uni_oof_path, env)

    # Pastikan dense_runpod_oof_pred.csv tersedia & hitung perbandingan berpasangan 160 pasien OOF
    dense_oof_path = ROOT / "results/dense_runpod_oof_pred.csv"
    if dense_oof_path.exists():
        pat_src = COLAB_RESULTS_DIR / "patients.csv" if (COLAB_RESULTS_DIR / "patients.csv").exists() else ROOT / "manifests/patients.csv"
        dev = pd.read_csv(pat_src).query("split == 'dev'").copy()
        uo = pd.read_csv(uni_oof_path)
        do = pd.read_csv(dense_oof_path)
        m = dev.merge(uo[["patient_id"] + [f"uni_s{s}" for s in seeds]], on="patient_id").merge(
            do[["patient_id"] + [f"dense_s{s}" for s in seeds]], on="patient_id"
        )
        per_seed = {}
        for s in seeds:
            au, ad = float(auc_safe(m.label, m[f"uni_s{s}"])), float(auc_safe(m.label, m[f"dense_s{s}"]))
            d, se, p = delong_paired(m.label.values, m[f"uni_s{s}"].values, m[f"dense_s{s}"].values)
            per_seed[str(s)] = dict(uni_oof_auc=au, dense_runpod_oof_auc=ad, delta=float(d), delong_se=float(se), delong_p=float(p))
        u_mean = m[[f"uni_s{s}" for s in seeds]].mean(axis=1).values
        d_mean = m[[f"dense_s{s}" for s in seeds]].mean(axis=1).values
        dm, sem, pm = delong_paired(m.label.values, u_mean, d_mean)
        p10_sum = dict(
            seeds=seeds,
            n_dev=len(m),
            per_seed=per_seed,
            averaged_pred_uni_oof_auc=float(auc_safe(m.label, u_mean)),
            averaged_pred_dense_runpod_oof_auc=float(auc_safe(m.label, d_mean)),
            averaged_pred_delta=float(dm),
            averaged_pred_delong_p=float(pm),
            **env,
        )
        json.dump(p10_sum, open(OUT / "p10_uni_vs_dense_runpod_oof.json", "w", encoding="utf-8"), indent=2)
        log("P10 OOF summary:", json.dumps(p10_sum, indent=2))

    # Juga simpan 5-seed UNI hold-out RunPod deterministik terpisah agar results/colab_original tetap utuh
    uni_dir = ROOT / "results/runpod_uni_det"
    uni_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT / "checkpoints/runpod_det"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    test_ids = list(Xu.splits["test"])
    ep = int(cfg["optim"]["final_epochs"])
    for s in cfg["revision"]["five_seeds"]:
        m, _, _ = Xu.train_model(best_cfg, Xu.splits["dev"], None, fixed_epochs=ep, seed=s)
        torch.save(m.state_dict(), ckpt_dir / f"abmil_uni_s{s}.pt")
        _, p = Xu.predict(m, test_ids)
        _merge_col(uni_dir / "holdout_pred.csv", test_ids, f"uni_s{s}", p)
        log(f"Model final UNI deterministik seed {s} tersimpan.")
    _stamp_csv(uni_dir / "holdout_pred.csv", env)
    _status("export_uni", True, model_store=str(det_store), seeds=seeds, **env)


def stage_p5(cfg):
    """Langkah 3 (P5): fold seed 42-44 deterministik di RunPod -> fullbag_oof_seeds.csv, dense_runpod_oof_pred.csv, & fixedk_pred.csv.
    Hold-out fixed-K seed 42 tetap memakai checkpoints/colab_original/final_model_7e86caa80d12.pt (arahan Pak Wahyudi 10 Des 2026)."""
    import shutil
    import torch
    from revision.egfr_revision_training import fixed_k_inference
    from src.train import Exp, _merge_col, train_fold_models

    _require("det_check")
    if not COLAB_MODEL.exists():
        raise SystemExit(f"ERROR: checkpoint Colab asli seed 42 tidak ditemukan: {COLAB_MODEL}")
    X = Exp(_context(cfg))
    env = _env_meta()
    best_cfg = _anchor_best_cfg(cfg)
    pat_src = COLAB_RESULTS_DIR / "patients.csv" if (COLAB_RESULTS_DIR / "patients.csv").exists() else ROOT / "manifests/patients.csv"
    pat = pd.read_csv(pat_src)

    det_store = Path(cfg["paths"]["model_store"]) / "deterministic"
    _verify_det_store_gpu(det_store, env)
    ckpt_dir = ROOT / "checkpoints/runpod_det"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ep = int(cfg["optim"]["final_epochs"])

    fullbag_path = ROOT / "results/fullbag_oof_seeds.csv"
    if fullbag_path.exists():
        fullbag_path.unlink()

    fold_models, final_models = {}, {}
    for s in cfg["revision"]["fixed_k_seeds"]:
        fold_models[s], oof = train_fold_models(X, best_cfg, s, save_dir=det_store)
        _merge_col(fullbag_path, list(oof), f"dense_s{s}", list(oof.values()))
        if int(s) == 42:
            final_models[s] = _load_final(X, best_cfg, COLAB_MODEL)
            log(f"Hold-out fixed-K seed 42 memakai checkpoint Colab asli: {COLAB_MODEL}")
        else:
            ckpt_path = ckpt_dir / f"abmil_dense_s{s}.pt"
            if ckpt_path.exists():
                final_models[s] = _load_final(X, best_cfg, ckpt_path)
            else:
                m, _, _ = X.train_model(best_cfg, X.splits["dev"], None, fixed_epochs=ep, seed=s)
                torch.save(m.state_dict(), ckpt_path)
                final_models[s] = m.eval()
                log(f"Model final DenseNet deterministik seed {s} tersimpan ke {ckpt_path}.")

    _stamp_csv(fullbag_path, env)
    dense_oof_path = ROOT / "results/dense_runpod_oof_pred.csv"
    shutil.copy2(fullbag_path, dense_oof_path)

    fk_path = ROOT / "results/fixedk_pred.csv"
    fixed_k_inference(X, pat, fold_models, final_models, seeds=tuple(cfg["revision"]["fixed_k_seeds"]),
                      n_runs=cfg["revision"]["fixed_k_runs"], K=cfg["revision"]["fixed_k"], out_csv=str(fk_path))
    _stamp_csv(fk_path, env)

    p5_meta = dict(
        oof_fold_models="runpod_deterministic_s42_s44",
        holdout_seed42_model=str(COLAB_MODEL),
        holdout_seed43_44_models="runpod_deterministic_s43_s44",
        model_store=str(det_store),
        **env,
    )
    json.dump(p5_meta, open(ROOT / "results/p5_metadata.json", "w", encoding="utf-8"), indent=2)
    n = len(pd.read_csv(fk_path))
    _status("p5", n == 200 * len(cfg["revision"]["fixed_k_seeds"]) * cfg["revision"]["fixed_k_runs"],
            rows=n, **p5_meta)


def stage_stats(cfg):
    """Langkah 1 (CPU): jalankan egfr_revision_stats.py pada artefak Colab asli (+ fixedk_pred.csv bila sudah ada)."""
    import shutil

    src_dir = COLAB_RESULTS_DIR if COLAB_RESULTS_DIR.exists() else ROOT / "data"
    Path("data").mkdir(exist_ok=True)
    for fn in ("patients.csv", "oof_pred.csv", "holdout_pred.csv"):
        p = src_dir / fn
        if p.exists():
            shutil.copy2(p, Path("data") / fn)
    for extra in (ROOT / "results/fixedk_pred.csv", ROOT / "results/fullbag_oof_seeds.csv"):
        if extra.exists():
            shutil.copy2(extra, Path("data") / extra.name)

    for c in ([sys.executable, "revision/egfr_revision_stats.py", "--data_dir", "data/", "--out_dir", "hasil_revisi/", "--results_dir", str(src_dir)],
              [sys.executable, "src/plots.py", "--per_seed_csv", "hasil_revisi/R1_6_per_seed_holdout.csv",
               "--out_path", "hasil_revisi/Fig3_revised.png", "--bars_csv", "hasil_revisi/fig3_bars.csv"]):
        log(" ".join(c))
        subprocess.run(c, check=True)
    _status("stats", True, data_source=str(src_dir), has_fixedk=(Path("data/fixedk_pred.csv").exists()))


def stage_p11(cfg):
    """Langkah 4 (P11): penghapusan patch memakai checkpoint Colab asli final_model_7e86caa80d12.pt."""
    from revision.egfr_revision_training import region_removal
    from revision.hooks import bind_hooks
    from src.train import Exp

    _require("env")
    if not COLAB_MODEL.exists():
        raise SystemExit(f"ERROR: checkpoint Colab asli tidak ditemukan: {COLAB_MODEL}")
    X = Exp(_context(cfg))
    best_cfg = _anchor_best_cfg(cfg)
    bind_hooks(X)
    pat_src = COLAB_RESULTS_DIR / "patients.csv" if (COLAB_RESULTS_DIR / "patients.csv").exists() else ROOT / "manifests/patients.csv"
    pat = pd.read_csv(pat_src)
    hold = pat[pat.split == "holdout"].copy()
    K_of = {pid: len(X.bag(pid)) for pid in hold.patient_id}
    res = region_removal(_load_final(X, best_cfg, COLAB_MODEL), hold, K_of,
                         fractions=tuple(cfg["revision"]["region_removal_fractions"]),
                         n_random=cfg["revision"]["region_removal_n_random"], seed=cfg["seed"],
                         out_dir="hasil_revisi/region_removal")
    log(res)
    _status("p11", True, model=str(COLAB_MODEL))


def _nested(cfg, smoke: bool):
    from revision import egfr_revision_training as ert
    from revision.hooks import bind_hooks
    from src.train import Exp

    _require("det_check")
    if not smoke:
        _require("p5")
    X = Exp(_context(cfg))
    bind_hooks(X)
    pat_src = COLAB_RESULTS_DIR / "patients.csv" if (COLAB_RESULTS_DIR / "patients.csv").exists() else ROOT / "manifests/patients.csv"
    dev = pd.read_csv(pat_src).query("split == 'dev'").copy()
    rv = cfg["revision"]
    if smoke:  # 2 konfigurasi x 2 outer fold: hanya memastikan hook & resume bekerja
        orig = (ert.LOSSES, ert.GRID, ert.POOLS)
        ert.LOSSES, ert.GRID, ert.POOLS = ["cw_bce"], ert.GRID[:1], ["attention", "mean"]
        try:
            s = ert.nested_cv(dev[dev.fold.isin([0, 1])], outer_seed=cfg["seed"], inner_seed=cfg["seed"], reduced=False,
                              out_dir="hasil_revisi/nested_smoke", use_existing_folds=True,
                              lock_pooling=rv["nested_lock_pooling"])
        finally:
            ert.LOSSES, ert.GRID, ert.POOLS = orig
        _status("p3_smoke", True, summary=s)
        return
    _require("p3_smoke")
    reduced = bool(rv.get("nested_reduced", False))
    s = ert.nested_cv(dev, outer_seed=cfg["seed"], inner_seed=cfg["seed"], reduced=reduced, out_dir="hasil_revisi/nested",
                      use_existing_folds=rv["nested_use_existing_folds"], lock_pooling=rv["nested_lock_pooling"])
    log(json.dumps(s, indent=1, default=float))
    if s["nested_pooled_auc"] < 0.60:
        log("PERINGATAN: nested CV < 0,60 -> LAPOR ke Pak Yudi (narasi naskah perlu disesuaikan).")
    _status("p3", True, summary=s)


STAGES = dict(env=stage_env, det_check=stage_det_check, gate=stage_gate,
              export_dense=stage_export_dense, export_uni=stage_export_uni,
              p5=stage_p5, stats=stage_stats, p11=stage_p11,
              p3_smoke=lambda c: _nested(c, True), p3=lambda c: _nested(c, False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=list(STAGES))
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    log(f"=== TAHAP {a.stage} ===")
    t0 = time.time()
    STAGES[a.stage](cfg)
    log(f"=== TAHAP {a.stage} selesai dalam {(time.time() - t0) / 60:.1f} menit ===")


if __name__ == "__main__":
    main()
