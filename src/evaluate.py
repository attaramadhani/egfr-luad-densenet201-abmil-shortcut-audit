"""Evaluation metrics, DeLong tests, stratified bootstrap CI, and two-sided permutation test (P7)."""
from __future__ import annotations

import itertools
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import beta, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def auc_safe(y, s) -> float:
    y = np.asarray(y)
    if y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, s))


def check_no_ties(scores) -> tuple[bool, int, int]:
    arr = np.asarray(scores)
    n_uniq = int(len(np.unique(arr)))
    return n_uniq == len(arr), n_uniq, len(arr)


def perm_test_auc(y, s, B: int = 20000, seed: int = 42) -> tuple[float, float]:
    """Two-sided label permutation test with finite-permutation correction (b+1)/(B+1) (P7)."""
    y = np.asarray(y)
    s = np.asarray(s)
    rng = np.random.default_rng(seed)
    a = roc_auc_score(y, s)
    perm = np.array([roc_auc_score(rng.permutation(y), s) for _ in range(B)])
    b = np.sum(np.abs(perm - 0.5) >= abs(a - 0.5))
    return float(a), float((b + 1) / (B + 1))


def stratified_boot_idx(y, rng: np.random.Generator) -> np.ndarray:
    """Resample Mutant (1) and Wild-Type (0) separately so every resample retains both classes."""
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def boot_ci(fn, y, *arrays, n: int = 2000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, int]:
    """Stratified percentile bootstrap CI matching egfr_revision_stats.py."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    arrs = [np.asarray(a) for a in arrays]
    vals = []
    for _ in range(n):
        i = stratified_boot_idx(y, rng)
        v = fn(y[i], *[a[i] for a in arrs])
        if np.isfinite(v):
            vals.append(v)
    vals_arr = np.array(vals)
    return float(np.quantile(vals_arr, alpha / 2)), float(np.quantile(vals_arr, 1 - alpha / 2)), len(vals)


def delong_components(y, s):
    """Fast DeLong (Sun & Xu 2014) structural components."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    tx, ty = stats.rankdata(pos), stats.rankdata(neg)
    tz = stats.rankdata(np.concatenate([pos, neg]))
    a = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    return float(a), v01, v10


def delong_test_vs_half(y, s):
    a, v01, v10 = delong_components(y, s)
    var = np.var(v01, ddof=1) / len(v01) + np.var(v10, ddof=1) / len(v10)
    se = float(np.sqrt(var))
    z = (a - 0.5) / se
    return a, se, float(z), float(2 * stats.norm.sf(abs(z)))


def delong_paired(y, s1, s2):
    a1, v01a, v10a = delong_components(y, s1)
    a2, v01b, v10b = delong_components(y, s2)
    s01 = np.cov(np.vstack([v01a, v01b]))
    s10 = np.cov(np.vstack([v10a, v10b]))
    m, n = len(v01a), len(v10a)
    var = (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / m + (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / n
    se = float(np.sqrt(var))
    z = (a1 - a2) / se
    return float(a1 - a2), se, float(2 * stats.norm.sf(abs(z)))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def metrics_at(y, p, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "thr": float(thr),
        "TP": int(tp),
        "FN": int(fn),
        "FP": int(fp),
        "TN": int(tn),
        "sens": float(recall_score(y, pred, zero_division=0)),
        "spec": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "ppv": float(precision_score(y, pred, zero_division=0)),
        "acc": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def wilcoxon_pairs(named: dict[str, list[float]]) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(named, 2):
        d = np.array(named[a]) - np.array(named[b])
        try:
            p = float(wilcoxon(named[a], named[b]).pvalue)
        except ValueError:
            p = float("nan")
        rows.append(
            dict(
                A=a,
                B=b,
                mean_diff_AUC=float(d.mean()),
                A_menang_di_fold=int((d > 0).sum()),
                B_menang_di_fold=int((d < 0).sum()),
                p_wilcoxon=p,
            )
        )
    return pd.DataFrame(rows)
