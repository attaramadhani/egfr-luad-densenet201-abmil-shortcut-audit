"""
egfr_revision_stats.py
======================
Analisis statistik tambahan untuk revisi IJIES (Paper ID 20267960).
Semua analisis di file ini HANYA membaca tabel prediksi per pasien,
jadi tidak perlu melatih ulang ABMIL. Bisa dijalankan di Colab CPU.

Menjawab komentar reviewer:
  R1.3  baseline shortcut dengan spesifikasi eksplisit + tabel site x kelas
        + analisis within-mixed-site
  R1.4  regresi OOF teradjust: model lengkap, diagnostik, bootstrap pasien
  R1.5  matching dengan spesifikasi eksplisit, diagnostik keseimbangan,
        CI berpasangan model - baseline, dekomposisi varians Monte Carlo vs seed
  R1.6  tabel AUROC per seed (untuk caption Fig. 3)
  R1.7  uji AUROC = 0.5 dengan hipotesis alternatif eksplisit
  R2.3  sensitivitas pemilihan kasus (trimming Wild-Type berpatch besar)
  R2.5  selisih berpasangan UNI - DenseNet201 dengan CI

---------------------------------------------------------------------------
INPUT (CSV, satu baris per pasien kecuali disebut lain)
---------------------------------------------------------------------------
patients.csv
    patient_id   : barcode TCGA-XX-XXXX
    label        : 1 = Mutant, 0 = Wild-Type
    split        : "dev" atau "holdout"
    fold         : 0..4 untuk dev (fold CV utama seed 42), kosong untuk holdout
    K            : jumlah patch yang lolos filter
    (tss diambil otomatis dari barcode, field kedua)

oof_pred.csv          patient_id, dense_s42   (prob OOF CV utama, 160 baris)
holdout_pred.csv      patient_id, dense_s42..dense_s46, uni_s42..uni_s46
                      (kolom UNI boleh tidak ada; analisis R2.5 dilewati)
fixedk_pred.csv       (opsional, format panjang)
                      patient_id, split, seed, run, score
                      split = dev (OOF) / holdout; run = ulangan sampling 2.000 patch
fullbag_oof_seeds.csv (opsional) patient_id, dense_s42..dense_s46 untuk OOF
                      (dibutuhkan untuk memisahkan varians seed pada OOF)

Pemakaian:
    python egfr_revision_stats.py --data_dir data/ --out_dir hasil_revisi/
Semua angka ditulis ke hasil_revisi/ringkasan.txt dan CSV per analisis.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 20261128
N_BOOT = 2000
N_PERM = 20000
EPS = 1e-6
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


# ---------------------------------------------------------------------------
# AUROC, DeLong, bootstrap
# ---------------------------------------------------------------------------
def auc(y, s):
    y = np.asarray(y)
    if y.min() == y.max():
        return np.nan
    return roc_auc_score(y, s)


def _midrank(x):
    return stats.rankdata(x)


def delong_components(y, s):
    """Structural components (Sun & Xu 2014 fast DeLong)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    tx, ty = _midrank(pos), _midrank(neg)
    tz = _midrank(np.concatenate([pos, neg]))
    a = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    return a, v01, v10


def delong_test_vs_half(y, s):
    a, v01, v10 = delong_components(y, s)
    var = np.var(v01, ddof=1) / len(v01) + np.var(v10, ddof=1) / len(v10)
    z = (a - 0.5) / np.sqrt(var)
    return a, np.sqrt(var), z, 2 * stats.norm.sf(abs(z))


def delong_paired(y, s1, s2):
    a1, v01a, v10a = delong_components(y, s1)
    a2, v01b, v10b = delong_components(y, s2)
    s01 = np.cov(np.vstack([v01a, v01b]))
    s10 = np.cov(np.vstack([v10a, v10b]))
    m, n = len(v01a), len(v10a)
    var = (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / m + (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / n
    z = (a1 - a2) / np.sqrt(var)
    return a1 - a2, np.sqrt(var), 2 * stats.norm.sf(abs(z))


def stratified_boot_idx(y, rng):
    """Resample positives and negatives separately: every resample keeps both
    classes, so no resample fails (answers R1.7 'failed one-class resamples')."""
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def boot_ci(fn, y, *arrays, n=N_BOOT, seed=SEED, alpha=0.05):
    """Stratified percentile bootstrap of a statistic fn(y, *arrays)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    arrs = [np.asarray(a) for a in arrays]
    vals = []
    for _ in range(n):
        i = stratified_boot_idx(y, rng)
        v = fn(y[i], *[a[i] for a in arrs])
        if np.isfinite(v):
            vals.append(v)
    vals = np.array(vals)
    return np.quantile(vals, alpha / 2), np.quantile(vals, 1 - alpha / 2), len(vals)


def cluster_boot_ci(fn, df, cluster_col, n=N_BOOT, seed=SEED, alpha=0.05):
    """Bootstrap over clusters (e.g. sites or matched sets)."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster_col)}
    keys = np.array(list(groups))
    vals, failed = [], 0
    for _ in range(n):
        pick = rng.choice(keys, len(keys))
        d = pd.concat([groups[k] for k in pick], ignore_index=True)
        v = fn(d)
        if np.isfinite(v):
            vals.append(v)
        else:
            failed += 1
    vals = np.array(vals)
    return np.quantile(vals, alpha / 2), np.quantile(vals, 1 - alpha / 2), failed


# ---------------------------------------------------------------------------
# R1.7  Tests of AUROC = 0.5 with explicit alternatives
# ---------------------------------------------------------------------------
def exact_u_distribution(n1, n0):
    """Exact null distribution of U (no ties) by the Mann-Whitney recursion."""
    from math import comb
    dp = [[None] * (n0 + 1) for _ in range(n1 + 1)]
    for i in range(n1 + 1):
        for j in range(n0 + 1):
            if i == 0 or j == 0:
                dp[i][j] = np.array([1], dtype=object)
                continue
            a, b = dp[i - 1][j], dp[i][j - 1]
            r = np.zeros(max(len(a) + j, len(b)), dtype=object)
            r[j:j + len(a)] += a
            r[:len(b)] += b
            dp[i][j] = r
    d = dp[n1][n0]
    return np.array([float(x) for x in d]) / comb(n1 + n0, n1)


def r17_tests(y, s, tag):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    n1, n0 = int(y.sum()), int((1 - y).sum())
    a, se, z, p_delong = delong_test_vs_half(y, s)
    U = a * n1 * n0
    ties = len(np.unique(s)) < len(s)
    out = {"set": tag, "n_mutant": n1, "n_wildtype": n0, "AUROC": a, "U": U,
           "ties_in_scores": bool(ties), "DeLong_SE": se,
           "DeLong_p_two_sided": p_delong}
    if not ties:
        pmf = exact_u_distribution(n1, n0)
        u = int(round(U))
        p_hi = pmf[u:].sum()
        p_lo = pmf[: u + 1].sum()
        out["exactMW_p_one_sided_greater"] = p_hi
        out["exactMW_p_two_sided"] = min(1.0, 2 * min(p_hi, p_lo))
    else:
        mw = stats.mannwhitneyu(s[y == 1], s[y == 0], alternative="two-sided", method="asymptotic")
        out["MW_p_two_sided_asymptotic_tie_corrected"] = mw.pvalue
    # Label permutation with AUROC as statistic, finite-permutation correction (b+1)/(B+1)
    rng = np.random.default_rng(SEED)
    perm = np.array([roc_auc_score(rng.permutation(y), s) for _ in range(N_PERM)])
    out["perm_p_one_sided_greater"] = (np.sum(perm >= a) + 1) / (N_PERM + 1)
    out["perm_p_two_sided_abs"] = (np.sum(np.abs(perm - 0.5) >= abs(a - 0.5)) + 1) / (N_PERM + 1)
    lo, hi, nok = boot_ci(lambda yy, ss: auc(yy, ss), y, s)
    out.update({"boot_CI_low": lo, "boot_CI_high": hi, "boot_valid_resamples": nok,
                "boot_scheme": "stratified by class, percentile, 2000 resamples"})
    return out


# ---------------------------------------------------------------------------
# R1.3  Shortcut baselines with explicit, fold-internal specification
# ---------------------------------------------------------------------------
@dataclass
class BaselineSpec:
    C: float = 1.0
    penalty: str = "l2"
    fit_intercept: bool = True
    class_weight: str | None = None   # tulis sesuai yang benar-benar dipakai di naskah lama
    solver: str = "lbfgs"
    max_iter: int = 5000


def _design(train, test, kind):
    blocks_tr, blocks_te = [], []
    if kind in ("site", "both"):
        # TSS yang tidak muncul di fold latih -> semua kolom 0 -> prediksi = intercept + suku K
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        blocks_tr.append(enc.fit_transform(train[["tss"]]))
        blocks_te.append(enc.transform(test[["tss"]]))
    if kind in ("count", "both"):
        sc = StandardScaler()   # log10 K distandardisasi HANYA dengan statistik fold latih
        blocks_tr.append(sc.fit_transform(np.log10(train[["K"]].values)))
        blocks_te.append(sc.transform(np.log10(test[["K"]].values)))
    return np.hstack(blocks_tr), np.hstack(blocks_te)


def fit_baseline(train, test, kind, spec=BaselineSpec()):
    import inspect
    Xtr, Xte = _design(train, test, kind)
    sig = inspect.signature(LogisticRegression.__init__).parameters
    kw = dict(C=spec.C, fit_intercept=spec.fit_intercept,
              class_weight=spec.class_weight, solver=spec.solver, max_iter=spec.max_iter)
    if "penalty" in sig:
        if spec.penalty != "l2":
            kw["penalty"] = spec.penalty
    elif spec.penalty == "l1":
        kw["l1_ratio"] = 1.0
    elif spec.penalty is None:
        kw["C"] = np.inf
    else:
        kw["l1_ratio"] = 0.0
    m = LogisticRegression(**kw)
    m.fit(Xtr, train["label"].values)
    p = np.round(m.predict_proba(Xte)[:, 1], 12)
    return p, m.decision_function(Xte)


def r13_baselines(pat):
    dev = pat[pat.split == "dev"].copy()
    hold = pat[pat.split == "holdout"].copy()
    rows = []
    for kind in ("site", "count", "both"):
        dev[f"bl_{kind}"] = np.nan
        dev[f"bl_{kind}_logit"] = np.nan
        n_unseen = 0
        for f in sorted(dev.fold.unique()):
            tr, te = dev[dev.fold != f], dev[dev.fold == f]
            n_unseen += int((~te.tss.isin(tr.tss)).sum())
            p, lg = fit_baseline(tr, te, kind)
            dev.loc[te.index, f"bl_{kind}"] = p
            dev.loc[te.index, f"bl_{kind}_logit"] = lg
        p, lg = fit_baseline(dev, hold, kind)
        hold[f"bl_{kind}"] = p
        hold[f"bl_{kind}_logit"] = lg
        rows.append({"baseline": kind, "dev_OOF_patients_from_unseen_site": n_unseen,
                     "holdout_patients_from_unseen_site": int((~hold.tss.isin(dev.tss)).sum())})
    return dev, hold, pd.DataFrame(rows)


def site_table(pat):
    t = pat.pivot_table(index="tss", columns=["split", "label"], values="patient_id",
                        aggfunc="count", fill_value=0)
    t.columns = [f"{s}_{'Mut' if l == 1 else 'WT'}" for s, l in t.columns]
    return t.reset_index()


def within_mixed_site(df, score_col, tag):
    """(a) AUROC pooled over sites that contain both classes in this set;
    (b) site-stratified AUROC: only Mutant-WildType pairs from the SAME site are
        compared (removes all between-site information). CI by site-cluster bootstrap."""
    g = df.groupby("tss").label.agg(["min", "max"])
    mixed = g[(g["min"] == 0) & (g["max"] == 1)].index
    d = df[df.tss.isin(mixed)]

    def strat_auc(dd):
        num = den = 0.0
        for _, s in dd.groupby("tss"):
            p, n = s[s.label == 1][score_col].values, s[s.label == 0][score_col].values
            if len(p) and len(n):
                cmp = (p[:, None] > n[None, :]).sum() + 0.5 * (p[:, None] == n[None, :]).sum()
                num += cmp
                den += len(p) * len(n)
        return num / den if den else np.nan

    pooled = auc(d.label, d[score_col])
    lo_p, hi_p, _ = boot_ci(lambda yy, ss: auc(yy, ss), d.label.values, d[score_col].values)
    # bootstrap clusters: relabel duplicates so the same site drawn twice stays two clusters
    def strat_boot(dd):
        return strat_auc(dd)
    rng = np.random.default_rng(SEED)
    sites = list(mixed)
    vals = []
    for _ in range(N_BOOT):
        pick = rng.choice(sites, len(sites))
        parts = []
        for j, sname in enumerate(pick):
            x = d[d.tss == sname].copy()
            x["tss"] = f"{sname}_{j}"
            parts.append(x)
        v = strat_boot(pd.concat(parts))
        if np.isfinite(v):
            vals.append(v)
    st = strat_auc(d)
    return {"set": tag, "score": score_col, "n_mixed_sites": len(mixed), "n_patients": len(d),
            "n_mutant": int(d.label.sum()), "n_pairs_within_site":
                int(sum((s.label == 1).sum() * (s.label == 0).sum() for _, s in d.groupby("tss"))),
            "pooled_AUROC_mixed_sites": pooled, "pooled_CI": (lo_p, hi_p),
            "site_stratified_AUROC": st,
            "site_stratified_CI_site_bootstrap": (np.quantile(vals, .025), np.quantile(vals, .975)) if vals else (np.nan, np.nan)}


# ---------------------------------------------------------------------------
# R1.4  Adjusted OOF regression, fully specified, with diagnostics + bootstrap
# ---------------------------------------------------------------------------
def logit_clip(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def r14_adjusted(dev, model_col="dense_s42"):
    import statsmodels.api as sm
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    d = dev.copy()
    d["x_model"] = logit_clip(d[model_col])          # skor = logit prob OOF ABMIL, clip [1e-6, 1-1e-6]
    d["x_logK"] = np.log10(d["K"])
    d["x_site"] = d["bl_site_logit"]                  # logit baseline site, OOF (fit di fold latih)
    cols = ["x_model", "x_logK", "x_site"]
    mu, sd = d[cols].mean(), d[cols].std(ddof=0)      # standardisasi pada 160 kasus OOF (post hoc)
    Z = (d[cols] - mu) / sd
    X = sm.add_constant(Z)
    fit = sm.Logit(d.label.values, X).fit(disp=0)
    vif = {c: variance_inflation_factor(X.values, i) for i, c in enumerate(X.columns) if c != "const"}
    infl = fit.get_influence()
    cooks = infl.cooks_distance[0]
    # Hosmer-Lemeshow (deciles) sebagai diagnostik kalibrasi model regresi
    pr = fit.predict(X)
    q = pd.qcut(pr, 10, duplicates="drop")
    hl = d.assign(pr=pr, q=q).groupby("q", observed=True).agg(o=("label", "sum"), e=("pr", "sum"), n=("label", "size"))
    hl_stat = (((hl.o - hl.e) ** 2) / (hl.e * (1 - hl.e / hl.n))).sum()
    hl_p = stats.chi2.sf(hl_stat, len(hl) - 2)
    # Bootstrap pasien (stratified) — standardisasi diulang di tiap resample
    rng = np.random.default_rng(SEED)
    ors = []
    for _ in range(N_BOOT):
        i = stratified_boot_idx(d.label.values, rng)
        dd = d.iloc[i]
        zz = (dd[cols] - dd[cols].mean()) / dd[cols].std(ddof=0)
        try:
            f = sm.Logit(dd.label.values, sm.add_constant(zz)).fit(disp=0)
            ors.append(np.exp(f.params["x_model"]))
        except Exception:
            pass
    # Bootstrap per fold-cluster: resample fold CV utuh (menghormati ketergantungan
    # antar-prediksi yang berasal dari model fold yang sama)
    fold_or = []
    folds = d.fold.unique()
    for _ in range(N_BOOT):
        pick = rng.choice(folds, len(folds))
        dd = pd.concat([d[d.fold == f] for f in pick])
        if dd.label.nunique() < 2:
            continue
        zz = (dd[cols] - dd[cols].mean()) / dd[cols].std(ddof=0)
        try:
            f = sm.Logit(dd.label.values, sm.add_constant(zz)).fit(disp=0)
            fold_or.append(np.exp(f.params["x_model"]))
        except Exception:
            pass
    tab = pd.DataFrame({"coef": fit.params, "SE": fit.bse, "OR_per_SD": np.exp(fit.params),
                        "Wald_low": np.exp(fit.conf_int()[0]), "Wald_high": np.exp(fit.conf_int()[1]),
                        "p": fit.pvalues})
    diag = {"n": len(d), "events": int(d.label.sum()), "events_per_parameter": d.label.sum() / 3,
            "McFadden_R2": fit.prsquared, "VIF": vif, "max_Cooks_D": float(cooks.max()),
            "n_Cooks_gt_4_over_n": int((cooks > 4 / len(d)).sum()),
            "HosmerLemeshow_chi2": hl_stat, "HosmerLemeshow_p": hl_p,
            "corr_spearman": d[cols].corr("spearman").round(3).to_dict(),
            "OR_model_patient_bootstrap_CI": (np.quantile(ors, .025), np.quantile(ors, .975)),
            "OR_model_fold_cluster_bootstrap_CI": (np.quantile(fold_or, .025), np.quantile(fold_or, .975)),
            "standardisation": "mean/SD estimated on the 160 OOF cases; re-estimated in every bootstrap resample",
            "logit_clip": [EPS, 1 - EPS]}
    return tab, diag


# ---------------------------------------------------------------------------
# R1.5  Matching with explicit specification + balance + paired uncertainty
# ---------------------------------------------------------------------------
@dataclass
class MatchSpec:
    ratio: int = 1
    caliper_sd: float | None = None   # None = tanpa caliper (sesuai Sel 35)
    order: str = "ascending_K"       # "ascending_K" (Sel 35 utama), "random" (sensitivitas), atau "descending_K"
    seed: int = 42
    replace: bool = False


def greedy_match(df, spec: MatchSpec):
    """Greedy nearest-neighbour matching on log10 K, Mutant -> Wild-Type."""
    d = df.copy()
    d["lk"] = np.log10(d.K)
    mut = d[d.label == 1]
    wt = d[d.label == 0]
    if spec.order == "random":
        mut = mut.sample(frac=1, random_state=spec.seed)
    elif spec.order == "ascending_K":
        mut = mut.sort_values("lk", ascending=True)
    elif spec.order == "descending_K":
        mut = mut.sort_values("lk", ascending=False)
    else:
        raise ValueError(f"Unknown MatchSpec.order: {spec.order}")
    cal = None if spec.caliper_sd is None else spec.caliper_sd * d.lk.std()
    avail = wt.copy()
    rows = []
    for j, (_, m) in enumerate(mut.iterrows()):
        dist = (avail.lk - m.lk).abs().sort_values()
        if cal is not None:
            dist = dist[dist <= cal]
        chosen = dist.index[: spec.ratio]
        if len(chosen) < spec.ratio:
            continue
        rows.append(m.to_frame().T.assign(set_id=j))
        rows.append(avail.loc[chosen].assign(set_id=j))
        if not spec.replace:
            avail = avail.drop(chosen)
    out = pd.concat(rows)
    out["label"] = out.label.astype(int)
    return out


def smd(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)


def balance(m):
    mt, wt = m[m.label == 1], m[m.label == 0]
    lk_m, lk_w = np.log10(mt.K.astype(float)), np.log10(wt.K.astype(float))
    p_mw = stats.mannwhitneyu(lk_m, lk_w).pvalue
    # site balance: total variation distance between site distributions + Cramer's V
    pm = mt.tss.value_counts(normalize=True)
    pw = wt.tss.value_counts(normalize=True)
    tvd = 0.5 * pm.subtract(pw, fill_value=0).abs().sum()
    ct = pd.crosstab(m.tss, m.label)
    chi2 = stats.chi2_contingency(ct)[0] if ct.shape[0] > 1 else 0.0
    cv = np.sqrt(chi2 / (len(m) * (min(ct.shape) - 1))) if min(ct.shape) > 1 else np.nan
    return {"SMD_log10K": smd(lk_m, lk_w), "median_K_mut": float(mt.K.median()),
            "median_K_wt": float(wt.K.median()), "MW_p_log10K": p_mw,
            "site_TVD": tvd, "site_CramersV": cv}


def paired_delta_matched(m, a, b):
    """Model minus baseline AUROC in a matched sample; bootstrap over matched sets."""
    def f(dd):
        return auc(dd.label, dd[a]) - auc(dd.label, dd[b])
    # matched-set bootstrap: relabel duplicates
    rng = np.random.default_rng(SEED)
    ids = m.set_id.unique()
    g = {k: v for k, v in m.groupby("set_id")}
    vals = []
    for _ in range(N_BOOT):
        dd = pd.concat([g[k] for k in rng.choice(ids, len(ids))])
        v = f(dd)
        if np.isfinite(v):
            vals.append(v)
    return f(m), np.quantile(vals, .025), np.quantile(vals, .975)


def r15_matching(dev, hold, specs, return_sets: bool = False):
    rows = []
    matched_sets = []
    for setname, df in (("OOF", dev), ("Hold-out", hold)):
        for spec in specs:
            m = greedy_match(df, spec)
            m_export = m[["patient_id", "label", "split", "K", "tss", "set_id"]].copy()
            m_export["eval_set"] = setname
            m_export["ratio"] = f"1:{spec.ratio}"
            m_export["order"] = spec.order
            m_export["seed"] = spec.seed
            matched_sets.append(m_export)
            r = {"set": setname, "ratio": f"1:{spec.ratio}", "order": spec.order, "seed": spec.seed,
                 "caliper_sd": spec.caliper_sd, "replace": spec.replace,
                 "n": len(m), "n_mutant": int(m.label.sum()),
                 "AUROC_model": auc(m.label, m.dense_s42),
                 "AUROC_site": auc(m.label, m.bl_site), "AUROC_count": auc(m.label, m.bl_count)}
            r.update(balance(m))
            for bl in ("bl_site", "bl_count"):
                dlt, lo, hi = paired_delta_matched(m, "dense_s42", bl)
                r[f"delta_model_minus_{bl}"] = dlt
                r[f"delta_{bl}_CI"] = (lo, hi)
            rows.append(r)
    if return_sets:
        return pd.DataFrame(rows), pd.concat(matched_sets, ignore_index=True)
    return pd.DataFrame(rows)


def r15_fixedk_variance(fk, pat):
    """Separate Monte Carlo (patch sampling) variance from training-seed variance.
    AUROC per (split, seed, run); two-level random-effects decomposition."""
    fk = fk.merge(pat[["patient_id", "label"]], on="patient_id")
    per_rows = []
    for (sp_val, sd_val, rn_val), g in fk.groupby(["split", "seed", "run"]):
        per_rows.append({"split": sp_val, "seed": sd_val, "run": rn_val, "auc": auc(g.label, g.score)})
    a = pd.DataFrame(per_rows)
    out = []
    for sp, g in a.groupby("split"):
        n_seed, n_run = g.seed.nunique(), g.run.nunique()
        within = g.groupby("seed").auc.var(ddof=1).mean() if n_run > 1 else np.nan   # MC
        seed_means = g.groupby("seed").auc.mean()
        between = seed_means.var(ddof=1) - (within / n_run if n_run > 1 else 0) if n_seed > 1 else np.nan
        out.append({"split": sp, "n_seeds": n_seed, "n_runs_per_seed": n_run,
                    "mean_AUROC": g.auc.mean(), "SD_MonteCarlo": np.sqrt(within) if within == within else np.nan,
                    "SD_seed": np.sqrt(max(between, 0)) if between == between else np.nan})
    return pd.DataFrame(out), a


def r15_explain_oof_drop(dev, fk, fullbag_df=None):
    """Compare full-bag vs fixed-K OOF AUROC from the SAME fold models (Pak Wahyudi 10 Des 2026)
    and inspect per-patient score shift by class and by K tertile."""
    fk_dev = fk[fk.split == "dev"]
    seeds = sorted(fk_dev.seed.unique()) if "seed" in fk_dev.columns else [42]
    f = fk_dev.groupby("patient_id").score.mean().rename("fixedk")
    d = dev.set_index("patient_id").join(f, how="inner")

    full_cols = []
    source_tag = "dev.dense_s42"
    if fullbag_df is not None:
        fb = fullbag_df.set_index("patient_id")
        cand = [f"dense_s{s}" for s in seeds if f"dense_s{s}" in fb.columns]
        if cand:
            full_cols = cand
            for c in cand:
                d[f"__fb_{c}"] = fb[c]
            d["fullbag_ref"] = d[[f"__fb_{c}" for c in cand]].mean(axis=1)
            source_tag = "fullbag_oof_seeds (" + ",".join(cand) + ")"
    if "fullbag_ref" not in d.columns:
        d["fullbag_ref"] = d["dense_s42"]

    d["shift_logit"] = logit_clip(d.fixedk) - logit_clip(d.fullbag_ref)
    d["K_tertile"] = pd.qcut(d.K, 3, labels=["low", "mid", "high"])
    s = d.groupby(["label", "K_tertile"], observed=True).shift_logit.agg(["count", "median", "mean"]).reset_index()
    rho = stats.spearmanr(d.fullbag_ref, d.fixedk).correlation
    rho_k = stats.spearmanr(d.shift_logit, np.log10(d.K)).correlation
    meta = {
        "fullbag_source": source_tag,
        "fullbag_OOF_AUROC_mean_pred": auc(d.label, d.fullbag_ref),
        "fixedk_OOF_AUROC_mean_pred": auc(d.label, d.fixedk),
        "spearman_full_vs_fixedK": rho,
        "spearman_shift_vs_log10K": rho_k,
    }
    if full_cols:
        per_seed_cmp = {}
        for sd, col in zip(seeds, full_cols):
            fk_sd = fk_dev[fk_dev.seed == sd].groupby("patient_id").score.mean()
            per_seed_cmp[str(sd)] = {
                "fullbag_OOF_AUROC": auc(d.label, d[f"__fb_{col}"]),
                "fixedk_OOF_mean_pred_AUROC": auc(d.label, fk_sd.reindex(d.index)),
            }
        meta["per_seed_full_vs_fixedk"] = per_seed_cmp
    return s, meta


# ---------------------------------------------------------------------------
# R2.3  Case-selection sensitivity (data-only)
# ---------------------------------------------------------------------------
def r23_trimming(dev, hold):
    """Drop Wild-Type slides whose K exceeds the maximum (or 90th pct) Mutant K in the same set,
    i.e. the part of the Wild-Type distribution created by largest-file-first selection."""
    rows = []
    for setname, df in (("OOF", dev), ("Hold-out", hold)):
        for q in (1.0, 0.9, 0.75):
            thr = df[df.label == 1].K.quantile(q)
            d = df[(df.label == 1) | (df.K <= thr)]
            lo, hi, _ = boot_ci(lambda yy, ss: auc(yy, ss), d.label.values, d.dense_s42.values)
            rows.append({"set": setname, "WT_K_cap_quantile_of_mutant_K": q, "K_cap": thr,
                         "n": len(d), "n_mutant": int(d.label.sum()),
                         "AUROC_model": auc(d.label, d.dense_s42), "CI": (lo, hi),
                         "AUROC_count": auc(d.label, d.bl_count), "AUROC_site": auc(d.label, d.bl_site)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# R2.5  Paired backbone comparison on the same hold-out set
# ---------------------------------------------------------------------------
def r25_backbones(hold, seeds=(42, 43, 44, 45, 46)):
    y = hold.label.values
    rows = []
    for s in seeds:
        a, b = hold[f"uni_s{s}"].values, hold[f"dense_s{s}"].values
        d, se, p = delong_paired(y, a, b)
        lo, hi, _ = boot_ci(lambda yy, aa, bb: auc(yy, aa) - auc(yy, bb), y, a, b)
        rows.append({"seed": s, "AUROC_UNI": auc(y, a), "AUROC_Dense": auc(y, b), "delta": d,
                     "boot_CI": (lo, hi), "DeLong_p": p})
    df = pd.DataFrame(rows)
    from statsmodels.stats.multitest import multipletests
    df["DeLong_p_Holm"] = multipletests(df.DeLong_p, method="holm")[1]
    # (i) AUROC of averaged predictions
    ua = hold[[f"uni_s{s}" for s in seeds]].mean(1).values
    da = hold[[f"dense_s{s}" for s in seeds]].mean(1).values
    d_avg, _, p_avg = delong_paired(y, ua, da)
    lo_a, hi_a, _ = boot_ci(lambda yy, aa, bb: auc(yy, aa) - auc(yy, bb), y, ua, da)
    # (ii) mean of per-seed AUROC difference (patients resampled jointly for all seeds)
    U = hold[[f"uni_s{s}" for s in seeds]].values
    D = hold[[f"dense_s{s}" for s in seeds]].values
    def mean_seed_delta(yy, uu, dd):
        return np.mean([auc(yy, uu[:, k]) - auc(yy, dd[:, k]) for k in range(uu.shape[1])])
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(N_BOOT):
        i = stratified_boot_idx(y, rng)
        vals.append(mean_seed_delta(y[i], U[i], D[i]))
    summ = {"AUROC_of_averaged_pred_UNI": auc(y, ua), "AUROC_of_averaged_pred_Dense": auc(y, da),
            "delta_averaged_pred": d_avg, "delta_averaged_pred_CI": (lo_a, hi_a), "DeLong_p_averaged": p_avg,
            "mean_seed_AUROC_UNI": df.AUROC_UNI.mean(), "SD_UNI": df.AUROC_UNI.std(ddof=1),
            "mean_seed_AUROC_Dense": df.AUROC_Dense.mean(), "SD_Dense": df.AUROC_Dense.std(ddof=1),
            "mean_seed_delta": mean_seed_delta(y, U, D),
            "mean_seed_delta_CI": (np.quantile(vals, .025), np.quantile(vals, .975))}
    return df, summ


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--results_dir", default=None, help="Optional repo results/ directory for baselines_pred.csv & matching_sets.csv")
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--n_perm", type=int, default=N_PERM)
    args = ap.parse_args()
    globals()["N_BOOT"] = args.n_boot
    globals()["N_PERM"] = args.n_perm
    os.makedirs(args.out_dir, exist_ok=True)
    if args.results_dir:
        os.makedirs(args.results_dir, exist_ok=True)
    P = lambda f: os.path.join(args.data_dir, f)
    O = lambda f: os.path.join(args.out_dir, f)

    pat = pd.read_csv(P("patients.csv"))
    pat["tss"] = pat.patient_id.str.split("-").str[1]
    oof = pd.read_csv(P("oof_pred.csv"))
    ho = pd.read_csv(P("holdout_pred.csv"))

    # R1.3 site table
    st = site_table(pat)
    st.to_csv(O("R1_3_site_by_class.csv"), index=False)
    log("== R1.3 site x class table written:", len(st), "sites")

    dev, hold, unseen = r13_baselines(pat)
    dev = dev.merge(oof, on="patient_id")
    hold = hold.merge(ho, on="patient_id")
    unseen.to_csv(O("R1_3_unseen_sites.csv"), index=False)
    log("== R1.3 baselines (OHE handle_unknown=ignore; log10K standardised in-fold; intercept; C=1)")
    log(unseen.to_string(index=False))
    for name, df in (("OOF", dev), ("Hold-out", hold)):
        for c in ("dense_s42", "bl_site", "bl_count", "bl_both"):
            log(f"   {name:8s} {c:10s} AUROC = {auc(df.label, df[c]):.3f}")
        for bl in ("bl_site", "bl_count", "bl_both"):
            lo, hi, _ = boot_ci(lambda yy, a, b: auc(yy, a) - auc(yy, b), df.label.values, df.dense_s42.values, df[bl].values)
            log(f"   {name:8s} model - {bl}: {auc(df.label, df.dense_s42) - auc(df.label, df[bl]):+.3f} (paired boot CI {lo:+.3f} to {hi:+.3f})")
    wm = [within_mixed_site(dev, "dense_s42", "OOF"), within_mixed_site(hold, "dense_s42", "Hold-out"),
          within_mixed_site(dev, "bl_count", "OOF"), within_mixed_site(hold, "bl_count", "Hold-out")]
    pd.DataFrame(wm).to_csv(O("R1_3_within_mixed_site.csv"), index=False)
    log("== R1.3 within-mixed-site")
    for r in wm:
        log("  ", json.dumps(r, default=lambda x: round(float(x), 3)))

    # R1.4
    tab, diag = r14_adjusted(dev)
    tab.to_csv(O("R1_4_adjusted_regression.csv"))
    log("== R1.4 adjusted OOF regression\n" + tab.round(3).to_string())
    log(json.dumps(diag, indent=1, default=lambda x: round(float(x), 3) if np.isscalar(x) else str(x)))

    # R1.5 matching (utama: ascending_K sesuai Sel 35; sensitivitas: random seed 42)
    specs = [
        MatchSpec(ratio=1, order="ascending_K"),
        MatchSpec(ratio=2, order="ascending_K"),
        MatchSpec(ratio=1, order="random", seed=42),
        MatchSpec(ratio=2, order="random", seed=42),
    ]
    mt, m_sets = r15_matching(dev, hold, specs, return_sets=True)
    mt.to_csv(O("R1_5_matching.csv"), index=False)
    m_sets.to_csv(O("matching_sets.csv"), index=False)
    log("== R1.5 matching\n" + mt.round(3).to_string())

    bl_cols = ["patient_id", "split", "bl_site", "bl_site_logit", "bl_count", "bl_count_logit", "bl_both", "bl_both_logit"]
    baselines_df = pd.concat([dev[bl_cols], hold[bl_cols]], ignore_index=True)
    baselines_df.to_csv(O("baselines_pred.csv"), index=False)
    if args.results_dir:
        m_sets.to_csv(os.path.join(args.results_dir, "matching_sets.csv"), index=False)
        baselines_df.to_csv(os.path.join(args.results_dir, "baselines_pred.csv"), index=False)

    # R1.6 / R1.7
    seeds = [c for c in ho.columns if c.startswith("dense_s")]
    per_seed = pd.DataFrame({"seed": seeds, "holdout_AUROC": [auc(hold.label, hold[c]) for c in seeds]})
    per_seed.to_csv(O("R1_6_per_seed_holdout.csv"), index=False)
    log("== R1.6 per-seed hold-out AUROC\n" + per_seed.round(3).to_string(index=False))
    log(f"   mean {per_seed.holdout_AUROC.mean():.3f}  SD {per_seed.holdout_AUROC.std(ddof=1):.3f}  "
        f"range {per_seed.holdout_AUROC.min():.3f}-{per_seed.holdout_AUROC.max():.3f}")
    t = r17_tests(hold.label.values, hold.dense_s42.values, "Hold-out seed 42")
    json.dump(t, open(O("R1_7_tests.json"), "w"), indent=1, default=float)
    log("== R1.7 tests\n" + json.dumps(t, indent=1, default=lambda x: round(float(x), 4)))

    # R1.5 fixed-K
    if os.path.exists(P("fixedk_pred.csv")):
        fk = pd.read_csv(P("fixedk_pred.csv"))
        var, per = r15_fixedk_variance(fk, pat)
        var.to_csv(O("R1_5_fixedk_variance.csv"), index=False)
        per.to_csv(O("R1_5_fixedk_per_run.csv"), index=False)
        log("== R1.5 fixed-K variance decomposition\n" + var.round(3).to_string(index=False))
        fullbag_df = pd.read_csv(P("fullbag_oof_seeds.csv")) if os.path.exists(P("fullbag_oof_seeds.csv")) else None
        s, rho = r15_explain_oof_drop(dev, fk, fullbag_df=fullbag_df)
        s.to_csv(O("R1_5_fixedk_shift.csv"), index=False)
        log("== R1.5 OOF fixed-K shift by class/K tertile\n" + s.round(3).to_string(index=False))
        log(json.dumps(rho, default=float))
    else:
        log("!! fixedk_pred.csv tidak ada: dekomposisi Monte Carlo vs seed dilewati")

    # R2.3
    tr = r23_trimming(dev, hold)
    tr.to_csv(O("R2_3_trimming.csv"), index=False)
    log("== R2.3 case-selection trimming\n" + tr.round(3).to_string())

    # R2.5 (Hold-out 5-seed + OOF 3-seed RunPod deterministic)
    if any(c.startswith("uni_s") for c in ho.columns):
        per, summ = r25_backbones(hold)
        per.to_csv(O("R2_5_backbone_per_seed.csv"), index=False)
        log("== R2.5 UNI vs DenseNet201 (paired, same 40 cases)\n" + per.round(3).to_string(index=False))
        log(json.dumps(summ, indent=1, default=lambda x: round(float(x), 3) if np.isscalar(x) else str(x)))

    if os.path.exists(P("uni_oof_pred.csv")) and os.path.exists(P("dense_runpod_oof_pred.csv")):
        uo = pd.read_csv(P("uni_oof_pred.csv"))
        do = pd.read_csv(P("dense_runpod_oof_pred.csv"))
        oof_seeds = sorted(
            int(c.removeprefix("uni_s"))
            for c in uo.columns
            if c.startswith("uni_s") and f"dense_s{c.removeprefix('uni_s')}" in do.columns
        )
        if oof_seeds:
            m_oof = dev[["patient_id", "label"]].merge(
                uo[["patient_id"] + [f"uni_s{s}" for s in oof_seeds]], on="patient_id"
            ).merge(
                do[["patient_id"] + [f"dense_s{s}" for s in oof_seeds]], on="patient_id"
            )
            per_o, summ_o = r25_backbones(m_oof, seeds=tuple(oof_seeds))
            per_o.to_csv(O("R2_5_oof_backbone_per_seed.csv"), index=False)
            log(f"== R2.5 OOF UNI vs DenseNet201 (paired, same {len(m_oof)} cases, RunPod)\n" + per_o.round(3).to_string(index=False))
            log(json.dumps(summ_o, indent=1, default=lambda x: round(float(x), 3) if np.isscalar(x) else str(x)))

    # Tabel 5: CI bootstrap terstratifikasi (2.000 resample, persentil) untuk K-matched 1:1/1:2 & fixed-K Colab
    t5_rows = []
    dev_idx = dev.set_index("patient_id")
    hold_idx = hold.set_index("patient_id")
    for eval_set, ref_df in (("OOF", dev_idx), ("Hold-out", hold_idx)):
        for ratio in ("1:1", "1:2"):
            sub = m_sets[(m_sets.eval_set == eval_set) & (m_sets.ratio == ratio) & (m_sets["order"] == "ascending_K")]
            d = ref_df.loc[sub.patient_id]
            for col, metric_lbl in (("dense_s42", "Model"), ("bl_site", "Site"), ("bl_count", "Count")):
                lo, hi, n_ok = boot_ci(lambda yy, ss: auc(yy, ss), d.label.values, d[col].values)
                t5_rows.append(dict(analysis=f"K-matched {ratio}", eval_set=eval_set, metric=metric_lbl,
                                    n=len(d), n_mutant=int(d.label.sum()), auroc=auc(d.label.values, d[col].values),
                                    ci_low=lo, ci_high=hi, boot_valid=n_ok))
    fk_colab_path = P("fixedk_colab_mean_pred.csv")
    if os.path.exists(fk_colab_path):
        fkc = pd.read_csv(fk_colab_path)
        for eval_set, sp_val, ref_df in (("OOF", "dev", dev_idx), ("Hold-out", "holdout", hold_idx)):
            sub_fk = fkc[fkc.split == sp_val].set_index("patient_id").reindex(ref_df.index)
            lo, hi, n_ok = boot_ci(lambda yy, ss: auc(yy, ss), ref_df.label.values, sub_fk.fixedk_mean.values)
            t5_rows.append(dict(analysis="Fixed-K Colab (K=2000)", eval_set=eval_set, metric="Model",
                                n=len(ref_df), n_mutant=int(ref_df.label.sum()),
                                auroc=auc(ref_df.label.values, sub_fk.fixedk_mean.values),
                                ci_low=lo, ci_high=hi, boot_valid=n_ok))
    if t5_rows:
        t5_df = pd.DataFrame(t5_rows)
        t5_df.to_csv(O("R1_5_table5_stratified_ci.csv"), index=False)
        log("== Table 5 stratified bootstrap CIs (2000 resamples, percentile)\n" + t5_df.round(3).to_string(index=False))

    dev.to_csv(O("dev_with_baselines.csv"), index=False)
    hold.to_csv(O("holdout_with_baselines.csv"), index=False)
    open(O("ringkasan.txt"), "w").write("\n".join(LOG))
    print("\nSelesai. Ringkasan:", O("ringkasan.txt"))


if __name__ == "__main__":
    main()
