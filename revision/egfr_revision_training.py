"""
egfr_revision_training.py
=========================
Eksperimen revisi yang MEMBUTUHKAN pelatihan atau inferensi ABMIL (GPU, Colab A100).

  R1.1  Nested CV: seluruh prosedur seleksi (5 loss -> 24 tuning -> 3 pooling,
        early stopping, pemilihan epoch final = median best epoch) diulang di
        dalam setiap outer fold. Hasilnya estimasi yang bebas seleksi.
  R2.6  Eksperimen penghapusan region terkontrol: buang top-k patch beratensi
        tertinggi vs k patch acak, lalu inferensi ulang (tanpa melatih ulang).
  R2.3  (opsional) Kohort kontrol Wild-Type acak dari kasus eligible.

Skrip ini sengaja TIDAK berisi kode ABMIL Anda. Sambungkan tiga fungsi hook
di bagian "HOOKS" ke notebook yang sudah ada (fungsi yang dipakai untuk
naskah lama), supaya pipeline-nya identik.
"""
from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# ===========================================================================
# HOOKS — sambungkan ke kode notebook Anda
# ===========================================================================
def train_abmil(train_ids, val_ids, cfg: dict, seed: int, max_epochs: int,
                early_stopping: bool, fixed_epochs: int | None = None):
    """Latih ABMIL pada train_ids.
    - early_stopping=True : pilih epoch terbaik berdasarkan AUROC val_ids (patience 10)
    - fixed_epochs=N      : latih tepat N epoch, val_ids hanya untuk dicatat
    Return: (model, best_epoch, val_prob dict {patient_id: prob})"""
    raise NotImplementedError("Sambungkan ke fungsi training di notebook")


def predict_abmil(model, ids, patch_mask: dict | None = None):
    """Return dict {patient_id: prob}. patch_mask[pid] = boolean array panjang K
    (True = patch dipakai). Dipakai oleh R2.6."""
    raise NotImplementedError


def attention_weights(model, pid) -> np.ndarray:
    """Return vektor atensi a_k (panjang K) untuk satu slide."""
    raise NotImplementedError


def register_hooks(train_fn, predict_fn, attn_fn):
    """Bind train_abmil, predict_abmil, attention_weights at runtime (from revision/hooks.py or tests)."""
    globals()["train_abmil"] = train_fn
    globals()["predict_abmil"] = predict_fn
    globals()["attention_weights"] = attn_fn


# ===========================================================================
# Search space persis seperti Table 1 naskah
# ===========================================================================
BASE = dict(hidden=256, attn=128, dropout=0.25, lr=1e-4, pooling="attention")
LOSSES = ["bce", "cw_bce", "focal1", "focal2", "focal5"]
GRID = [dict(hidden=h, attn=a, dropout=d, lr=lr) for h, a, d, lr in
        itertools.product([128, 256], [64, 128], [0.1, 0.25, 0.5], [1e-4, 5e-5])]
POOLS = ["attention", "max", "mean"]


def cv_score(ids, labels, cfg, seed, n_splits=5):
    """Mean fold-wise AUROC + best epochs (early stopping) on inner folds."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    aucs, epochs = [], []
    for tr, va in skf.split(ids, labels):
        _, ep, prob = train_abmil(ids[tr], ids[va], cfg, seed, max_epochs=50, early_stopping=True)
        p = np.array([prob[i] for i in ids[va]])
        aucs.append(roc_auc_score(labels[va], p))
        epochs.append(ep)
    return float(np.mean(aucs)), epochs


def select_configuration(ids, labels, seed, reduced=False, log=None, lock_pooling=False):
    """Replicates S1 -> tuning -> S2 on the given (inner) data only."""
    hist = []
    # S1 loss
    best = None
    for loss in LOSSES:
        cfg = dict(BASE, loss=loss)
        m, ep = cv_score(ids, labels, cfg, seed)
        hist.append(dict(step="S1", cfg=cfg, auc=m, epochs=ep))
        if best is None or m > best[1]:
            best = (cfg, m, ep)
    loss = best[0]["loss"]
    # Tuning (reduced=True memakai 8 konfigurasi untuk menghemat GPU; laporkan jika dipakai)
    grid = GRID if not reduced else [g for g in GRID if g["dropout"] == 0.25]
    for g in grid:
        cfg = dict(BASE, **g, loss=loss)
        m, ep = cv_score(ids, labels, cfg, seed)
        hist.append(dict(step="tune", cfg=cfg, auc=m, epochs=ep))
        if m > best[1]:
            best = (cfg, m, ep)
    # S2 pooling
    for pool in POOLS:
        cfg = dict(best[0], pooling=pool)
        if pool == best[0]["pooling"]:
            continue
        m, ep = cv_score(ids, labels, cfg, seed)
        hist.append(dict(step="S2", cfg=cfg, auc=m, epochs=ep))
        if (not lock_pooling) and m > best[1]:
            best = (cfg, m, ep)
    final_epochs = int(np.median(best[2]))
    if log is not None:
        log.extend(hist)
    return best[0], best[1], final_epochs


# ===========================================================================
# R1.1 Nested CV
# ===========================================================================
def _runtime_env_meta() -> dict:
    try:
        import torch

        has_cuda = torch.cuda.is_available()
        return {
            "gpu_name": torch.cuda.get_device_name(0) if has_cuda else "cpu",
            "torch_version": torch.__version__,
            "cuda_version": getattr(torch.version, "cuda", None),
            "cudnn_version": torch.backends.cudnn.version() if has_cuda else None,
        }
    except ImportError:
        return {"gpu_name": "cpu", "torch_version": None, "cuda_version": None, "cudnn_version": None}


def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def _stamp_df_env(df: pd.DataFrame, env: dict) -> pd.DataFrame:
    out = df.copy()
    for k in ("gpu_name", "torch_version", "cuda_version", "cudnn_version"):
        out[k] = env.get(k)
    return out


def nested_cv(dev: pd.DataFrame, outer_seed=42, inner_seed=42, reduced=False, out_dir="nested",
              use_existing_folds: bool = True, lock_pooling: bool = False):
    """dev: kolom patient_id, label (160 kasus development SAJA; hold-out tidak disentuh).
    Untuk tiap outer fold: seluruh seleksi dijalankan di 4/5 data, konfigurasi terpilih
    dilatih ulang dengan epoch = median best epoch inner, lalu diprediksi SEKALI pada
    outer fold. Estimasi outer = estimasi yang bebas seleksi.
    Mendukung resume per fold via fold_<k>.json (D11) dan fold utama via kolom `fold` (D10).
    Auto-resume ditolak bila tipe GPU berbeda dari fold sebelumnya (aturan satu blok = satu GPU)."""
    os.makedirs(out_dir, exist_ok=True)
    env = _runtime_env_meta()
    ids = dev.patient_id.values
    y = dev.label.values
    if use_existing_folds and "fold" in dev.columns and dev["fold"].notna().all():
        folds_vals = dev["fold"].astype(int).values
        splits = [
            (np.where(folds_vals != f)[0], np.where(folds_vals == f)[0])
            for f in sorted(np.unique(folds_vals))
        ]
    else:
        outer = StratifiedKFold(5, shuffle=True, random_state=outer_seed)
        splits = list(outer.split(ids, y))

    preds, rows, history = {}, [], []
    for k, (tr, te) in enumerate(splits):
        ckpt_path = f"{out_dir}/fold_{k}.json"
        if os.path.exists(ckpt_path):
            with open(ckpt_path, encoding="utf-8") as f:
                saved = json.load(f)
            prev_gpu = (saved.get("env") or {}).get("gpu_name")
            if prev_gpu and env["gpu_name"] and prev_gpu != env["gpu_name"] and "cpu" not in (prev_gpu, env["gpu_name"]):
                raise RuntimeError(
                    f"STOP: auto-resume P3 ditolak karena fold_{k}.json dibuat di GPU '{prev_gpu}' "
                    f"sedangkan sesi ini memakai '{env['gpu_name']}'. Hapus '{out_dir}' dan ulang blok P3 dari awal."
                )
            preds.update({str(pid): float(val) for pid, val in saved["preds"].items()})
            rows.append(saved["row"])
            history.extend(saved["history"])
            _stamp_df_env(pd.DataFrame(rows), env).to_csv(f"{out_dir}/nested_outer.csv", index=False)
            continue

        h = []
        cfg, inner_auc, ep = select_configuration(
            ids[tr], y[tr], inner_seed, reduced, log=h, lock_pooling=lock_pooling
        )
        model, _, _ = train_abmil(ids[tr], ids[te], cfg, inner_seed, max_epochs=ep,
                                  early_stopping=False, fixed_epochs=ep)
        p = predict_abmil(model, ids[te])
        p_clean = {str(pid): float(p[pid]) for pid in ids[te]}
        preds.update(p_clean)
        outer_auc = roc_auc_score(y[te], [p_clean[str(i)] for i in ids[te]])
        row = dict(outer_fold=k, selected=json.dumps(cfg), inner_best_auc=float(inner_auc),
                   final_epochs=int(ep), outer_auc=float(outer_auc), **env)
        hist_rows = [dict(outer_fold=k, step=x["step"], auc=float(x["auc"]),
                          epochs=x["epochs"], cfg_json=json.dumps(x["cfg"]), **env) for x in h]
        _atomic_json({"outer_fold": k, "env": env, "row": row, "preds": p_clean, "history": hist_rows}, ckpt_path)
        rows.append(row)
        history.extend(hist_rows)
        _stamp_df_env(pd.DataFrame(rows), env).to_csv(f"{out_dir}/nested_outer.csv", index=False)

    pooled = roc_auc_score(y, [preds[str(i)] for i in ids])
    res = pd.DataFrame(rows)
    summary = dict(nested_foldwise_mean=res.outer_auc.mean(), nested_foldwise_sd=res.outer_auc.std(ddof=1),
                   nested_pooled_auc=pooled, inner_best_mean=res.inner_best_auc.mean(),
                   optimism_inner_minus_outer=res.inner_best_auc.mean() - res.outer_auc.mean(),
                   n_distinct_selected_configs=res.selected.nunique(), reduced_grid=reduced,
                   use_existing_folds=use_existing_folds, lock_pooling=lock_pooling, **env)
    _stamp_df_env(pd.DataFrame(history), env).to_csv(f"{out_dir}/nested_history.csv", index=False)
    _stamp_df_env(pd.DataFrame({"patient_id": ids, "label": y, "nested_oof": [preds[str(i)] for i in ids]}), env).to_csv(
        f"{out_dir}/nested_oof_pred.csv", index=False)
    _atomic_json(summary, f"{out_dir}/nested_summary.json")
    return summary


# ===========================================================================
# R2.6 Controlled region removal (no retraining)
# ===========================================================================
def region_removal(model, hold: pd.DataFrame, K_of: dict, fractions=(0.001, 0.01, 0.05),
                   n_random=10, seed=42, out_dir="region_removal"):
    """Untuk tiap slide hold-out: hapus top-f patch beratensi tertinggi, atau f patch acak
    (kontrol, diulang n_random kali), lalu inferensi ulang. Ukuran efek:
      - perubahan prob per slide (top vs acak)
      - AUROC hold-out setelah penghapusan
    Jika menghapus top patch mengubah prediksi jauh lebih besar dari penghapusan acak,
    itu bukti terkontrol bahwa keputusan bergantung pada region tersebut
    (tetap BUKAN bukti bahwa region itu bukan tumor; itu butuh patolog)."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)
    ids = hold.patient_id.values
    y = hold.label.values
    base = predict_abmil(model, ids)
    rows = []
    for f in fractions:
        top_masks, rand_masks = {}, [dict() for _ in range(n_random)]
        for pid in ids:
            K = K_of[pid]
            n = max(1, int(round(f * K)))
            a = attention_weights(model, pid)
            m = np.ones(K, bool)
            m[np.argsort(a)[::-1][:n]] = False
            top_masks[pid] = m
            for r in range(n_random):
                mr = np.ones(K, bool)
                mr[rng.choice(K, n, replace=False)] = False
                rand_masks[r][pid] = mr
        p_top = predict_abmil(model, ids, top_masks)
        p_rand = [predict_abmil(model, ids, rm) for rm in rand_masks]
        for pid, yy in zip(ids, y):
            pr = np.mean([pr_[pid] for pr_ in p_rand])
            rows.append(dict(fraction=f, patient_id=pid, label=yy, p_base=base[pid],
                             p_top_removed=p_top[pid], p_random_removed_mean=pr))
    df = pd.DataFrame(rows)
    df["abs_change_top"] = (df.p_top_removed - df.p_base).abs()
    df["abs_change_random"] = (df.p_random_removed_mean - df.p_base).abs()
    summ = []
    from scipy.stats import wilcoxon
    for f, g in df.groupby("fraction"):
        summ.append(dict(fraction=f,
                         median_abs_change_top=g.abs_change_top.median(),
                         median_abs_change_random=g.abs_change_random.median(),
                         wilcoxon_p=wilcoxon(g.abs_change_top, g.abs_change_random).pvalue,
                         auc_base=roc_auc_score(g.label, g.p_base),
                         auc_top_removed=roc_auc_score(g.label, g.p_top_removed),
                         auc_random_removed=roc_auc_score(g.label, g.p_random_removed_mean),
                         n_label_flips_top=int(((g.p_base >= .5) != (g.p_top_removed >= .5)).sum()),
                         n_label_flips_random=int(((g.p_base >= .5) != (g.p_random_removed_mean >= .5)).sum())))
    env = _runtime_env_meta()
    _stamp_df_env(df, env).to_csv(f"{out_dir}/per_slide.csv", index=False)
    _stamp_df_env(pd.DataFrame(summ), env).to_csv(f"{out_dir}/summary.csv", index=False)
    return pd.DataFrame(summ)


# ===========================================================================
# R2.3 (opsional) Random Wild-Type control cohort
# ===========================================================================
def random_wt_cohort(eligible_wt: pd.DataFrame, n=150, n_draws=5, seed=2026):
    """eligible_wt: semua kasus Wild-Type terverifikasi dengan slide 40x native
    (bukan hanya 150 yang terpilih). Mengembalikan daftar draw acak untuk
    ekstraksi fitur + CV ulang dengan konfigurasi TERKUNCI (tanpa tuning)."""
    rng = np.random.default_rng(seed)
    return [eligible_wt.sample(n=min(n, len(eligible_wt)), random_state=int(rng.integers(1e9)))
            for _ in range(n_draws)]


def fixed_k_inference(exp, patients_df: pd.DataFrame, fold_models_by_seed: dict,
                      final_models_by_seed: dict, seeds=(42, 43, 44), n_runs=5, K=2000,
                      out_csv="data/fixedk_pred.csv"):
    """P5: Inferensi fixed-K untuk memisahkan varians Monte Carlo vs varians seed model.
    OOF memakai model fold tempat pasien menjadi validasi; hold-out memakai model final seed."""
    import torch

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    fold_of = dict(
        zip(
            patients_df.loc[patients_df["split"] == "dev", "patient_id"],
            patients_df.loc[patients_df["split"] == "dev", "fold"].astype(int),
        )
    )
    rows = []
    for seed in seeds:
        for run in range(n_runs):
            rng = np.random.default_rng(1000 * seed + run)
            for r in patients_df.itertuples():
                pid, split = r.patient_id, r.split
                feats = exp.bag(pid)
                k_bag = len(feats)
                idx = rng.choice(k_bag, min(K, k_bag), replace=False)
                model = fold_models_by_seed[seed][fold_of[pid]] if split == "dev" else final_models_by_seed[seed]
                model.eval()
                with torch.no_grad():
                    lg, _ = model(feats[torch.as_tensor(idx, device=feats.device)])
                    score = float(torch.sigmoid(lg).item())
                rows.append((pid, split, seed, run, score))
    df = pd.DataFrame(rows, columns=["patient_id", "split", "seed", "run", "score"])
    df.to_csv(out_csv, index=False)
    return df


if __name__ == "__main__":
    print(__doc__)
    n_full = 5 * (len(LOSSES) + len(GRID) + 2) * 5
    print(f"Biaya nested CV penuh: {n_full} training inner + 5 refit "
          f"(~{n_full * 34 / 3600:.1f} jam A100 dengan ~34 s/training)")
