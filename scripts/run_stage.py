"""Satu pintu untuk semua tahap GPU/CPU revisi IJIES 20267960 di RunPod.

Jalankan dari root repo, SATU tahap per proses (supaya fitur DenseNet dan UNI tidak
pernah dimuat bersamaan):

    python scripts/run_stage.py --stage env
    python scripts/run_stage.py --stage gate          # WAJIB lulus dulu (0,713 / 0,774 / 525.058)
    python scripts/run_stage.py --stage export_dense  # model final seed 43-46 + checkpoint
    python scripts/run_stage.py --stage export_uni    # UNI seed 42-46 hold-out + UNI OOF (P10)
    python scripts/run_stage.py --stage p5            # model fold seed 42-44 + fixed-K
    python scripts/run_stage.py --stage stats         # skrip statistik + Fig. 3 (CPU)
    python scripts/run_stage.py --stage p11           # region removal (<1 jam)
    python scripts/run_stage.py --stage p3_smoke      # WAJIB sebelum p3
    nohup python scripts/run_stage.py --stage p3 > hasil_revisi/logs/p3.out 2>&1 &   # ±10 jam, auto-resume

Setiap tahap menulis status ke hasil_revisi/stage_status.json.
"""
from __future__ import annotations

import argparse
import json
import os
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


def _status(stage: str, ok: bool, **info):
    OUT.mkdir(parents=True, exist_ok=True)
    st = json.load(open(STATUS)) if STATUS.exists() else {}
    st[stage] = dict(ok=bool(ok), time=time.strftime("%Y-%m-%d %H:%M:%S"), **info)
    json.dump(st, open(STATUS, "w"), indent=1, default=float)


def _require(stage: str):
    st = json.load(open(STATUS)) if STATUS.exists() else {}
    if not st.get(stage, {}).get("ok"):
        raise SystemExit(f"ERROR: tahap '{stage}' belum lulus. Jalankan dulu: python scripts/run_stage.py --stage {stage}")


def _context(cfg):
    from src.preprocessing import load_context, make_paths

    paths = make_paths(cfg)
    return load_context(paths)


def _best(X):
    _, _, _, best_key, best_cfg, _ = X.run_all(train_missing=False)
    return best_key, best_cfg


def _load_final(X, cfg_model, ckpt):
    import torch

    from src.abmil import MILNet

    m = MILNet(X.IN_DIM, cfg_model["hidden"], cfg_model["attn"], cfg_model["dropout"], cfg_model["pooling"]).to(X.dev)
    m.load_state_dict(torch.load(ckpt, map_location=X.dev, weights_only=True))
    return m.eval()


# --------------------------------------------------------------------------- stages
def stage_env(cfg):
    import psutil
    import torch

    from src.abmil import MILNet, count_parameters

    v = write_software_versions(OUT / "software_versions.json")
    n = count_parameters(MILNet(cfg["encoder"]["in_dim"], cfg["abmil"]["hidden"], cfg["abmil"]["attn"], cfg["abmil"]["dropout"]))
    info = dict(versions=v, n_params=n, cuda=torch.cuda.is_available(),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                vram_gb=torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0,
                ram_gb=psutil.virtual_memory().total / 2**30, host=platform.node())
    log(json.dumps(info, indent=1, default=str))
    ok = n == cfg["gate"]["n_params"] and info["cuda"]
    _status("env", ok, **info)
    if not ok:
        raise SystemExit(f"ERROR: parameter {n} != {cfg['gate']['n_params']} atau CUDA tidak aktif.")


def stage_gate(cfg):
    """Fase 1: reproduksi angka lama. Tidak ada tahap lain yang boleh jalan sebelum ini lulus."""
    from src.evaluate import auc_safe, boot_ci, check_no_ties, perm_test_auc
    from src.preprocessing import inspect_macenko_reference
    from src.train import Exp, _merge_col, export_cv_table, export_final_models, export_patients_csv, train_fold_models

    _require("env")
    C = _context(cfg)
    json.dump(inspect_macenko_reference(C["paths"]), open(OUT / "macenko_reference_info.json", "w"), indent=1, default=str)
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

    # Bandingkan dengan prediksi lama yang tersimpan di Drive (bila ada)
    cmp = {}
    import glob
    old_h = sorted(glob.glob(f"{C['paths']['DIR_HOLD']}/holdout_predictions_*.csv"))
    old_o = sorted(glob.glob(f"{C['paths']['DIR_REV']}/C5_oof_predictions_*.csv"))
    if old_h:
        o = pd.read_csv(old_h[-1]).merge(ho, left_on="case_id", right_on="patient_id")
        cmp["holdout_max_abs_diff_vs_lama"] = float((o.prob_mutant - o.dense_s42).abs().max())
    if old_o:
        o = pd.read_csv(old_o[-1]).merge(oof_df, left_on="case_id", right_on="patient_id")
        cmp["oof_max_abs_diff_vs_lama"] = float((o.prob_mutant - o.dense_s42).abs().max())

    g = cfg["gate"]
    res = dict(best_key=best_key, best_cfg=best_cfg, cv_foldwise_mean=X.CV[best_key]["mean_auc"], cv_foldwise_sd=X.CV[best_key]["std_auc"],
               oof_auc_s42=a_oof, holdout_auc_s42=a_ho, holdout_ci95=[lo, hi], perm_p_two_sided=p_perm,
               no_ties=no_ties, n_unique_holdout=n_uniq, **cmp)
    ok = (abs(a_ho - g["holdout_auc_s42"]) <= g["tol"] and abs(a_oof - g["oof_auc_s42"]) <= g["tol"] and no_ties)
    json.dump(res, open(OUT / "gate_check.json", "w"), indent=1, default=float)
    log(json.dumps(res, indent=1, default=float))
    _status("gate", ok, **{k: res[k] for k in ("oof_auc_s42", "holdout_auc_s42", "perm_p_two_sided", "no_ties")})
    if not ok:
        raise SystemExit("STOP: angka lama TIDAK tereproduksi atau ada ties. Jangan lanjut; laporkan gate_check.json ke Pak Yudi.")
    if abs(p_perm - g["perm_p_two_sided_approx"]) > 0.01:
        log(f"PERINGATAN: p permutasi dua sisi {p_perm:.4f} jauh dari ~{g['perm_p_two_sided_approx']}. Laporkan.")
    log("GERBANG LULUS.")


def stage_export_dense(cfg):
    from src.train import Exp, export_final_models

    _require("gate")
    X = Exp(_context(cfg))
    _, best_cfg = _best(X)
    seeds = [s for s in cfg["revision"]["five_seeds"] if s != 42]
    export_final_models(X, best_cfg, seeds, "dense", int(cfg["optim"]["final_epochs"]))
    _status("export_dense", True, seeds=seeds)


def stage_export_uni(cfg):
    """UNI dimuat di proses terpisah (fitur DenseNet tidak ikut dimuat -> hemat memori).
    Konfigurasi ABMIL = konfigurasi final DenseNet (dibaca dari gate_check.json), tanpa tuning ulang."""
    from src.train import ExpUNI, _merge_col, export_final_models, train_fold_models

    _require("gate")
    best_cfg = json.load(open(OUT / "gate_check.json"))["best_cfg"]
    Xu = ExpUNI(_context(cfg))
    export_final_models(Xu, best_cfg, cfg["revision"]["five_seeds"], "uni", int(cfg["optim"]["final_epochs"]))
    _, oof = train_fold_models(Xu, best_cfg, 42, save_dir=cfg["paths"]["model_store"])   # fold utama yang sama (P10)
    _merge_col(ROOT / "results/uni_oof_pred.csv", list(oof), "uni_s42", list(oof.values()))
    _status("export_uni", True)


def stage_p5(cfg):
    from revision.egfr_revision_training import fixed_k_inference
    from src.train import Exp, _merge_col, train_fold_models

    _require("gate")
    _require("export_dense")
    X = Exp(_context(cfg))
    _, best_cfg = _best(X)
    pat = pd.read_csv("manifests/patients.csv")
    Path("data").mkdir(exist_ok=True)
    pat.to_csv("data/patients.csv", index=False)
    for fn in ("oof_pred.csv", "holdout_pred.csv"):
        pd.read_csv(f"results/{fn}").to_csv(f"data/{fn}", index=False)
    fold_models, final_models = {}, {}
    for s in cfg["revision"]["fixed_k_seeds"]:
        fold_models[s], oof = train_fold_models(X, best_cfg, s, save_dir=cfg["paths"]["model_store"])
        _merge_col(Path("data/fullbag_oof_seeds.csv"), list(oof), f"dense_s{s}", list(oof.values()))
        final_models[s] = _load_final(X, best_cfg, f"checkpoints/abmil_dense_s{s}.pt")
    fixed_k_inference(X, pat, fold_models, final_models, seeds=tuple(cfg["revision"]["fixed_k_seeds"]),
                      n_runs=cfg["revision"]["fixed_k_runs"], K=cfg["revision"]["fixed_k"], out_csv="data/fixedk_pred.csv")
    n = len(pd.read_csv("data/fixedk_pred.csv"))
    _status("p5", n == 200 * len(cfg["revision"]["fixed_k_seeds"]) * cfg["revision"]["fixed_k_runs"], rows=n)
    pd.read_csv("data/fixedk_pred.csv").to_csv("results/fixedk_pred.csv", index=False)


def stage_stats(cfg):
    _require("p5")
    for c in ([sys.executable, "revision/egfr_revision_stats.py", "--data_dir", "data/", "--out_dir", "hasil_revisi/", "--results_dir", "results/"],
              [sys.executable, "src/plots.py", "--per_seed_csv", "hasil_revisi/R1_6_per_seed_holdout.csv",
               "--out_path", "hasil_revisi/Fig3_revised.png", "--bars_csv", "hasil_revisi/fig3_bars.csv"]):
        log(" ".join(c))
        subprocess.run(c, check=True)
    _status("stats", True)


def stage_p11(cfg):
    from revision.egfr_revision_training import region_removal
    from revision.hooks import bind_hooks
    from src.train import Exp

    _require("export_dense")
    X = Exp(_context(cfg))
    _, best_cfg = _best(X)
    bind_hooks(X)
    pat = pd.read_csv("manifests/patients.csv")
    hold = pat[pat.split == "holdout"].copy()
    K_of = {pid: len(X.bag(pid)) for pid in hold.patient_id}
    res = region_removal(_load_final(X, best_cfg, "checkpoints/abmil_dense_s42.pt"), hold, K_of,
                         fractions=tuple(cfg["revision"]["region_removal_fractions"]),
                         n_random=cfg["revision"]["region_removal_n_random"], seed=cfg["seed"],
                         out_dir="hasil_revisi/region_removal")
    log(res)
    _status("p11", True)


def _nested(cfg, smoke: bool):
    from revision import egfr_revision_training as ert
    from revision.hooks import bind_hooks
    from src.train import Exp

    _require("gate")
    X = Exp(_context(cfg))
    bind_hooks(X)
    dev = pd.read_csv("manifests/patients.csv").query("split == 'dev'").copy()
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


STAGES = dict(env=stage_env, gate=stage_gate, export_dense=stage_export_dense, export_uni=stage_export_uni,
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
