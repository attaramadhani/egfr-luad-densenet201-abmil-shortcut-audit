"""ABMIL experiment engine (Sel 9–12, 27) and artifact exporter for revision P1/P5/P10."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .abmil import MILNet
from .features import BACKBONE_TAG, FORMAT_VER, PREP_TAG, UNI_BACKBONE_TAG, read_feature, read_feature_uni
from .io_utils import atomic_json, fail, log

try:
    import torch
    import torch.nn.functional as F

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

HIDDEN_GRID = [128, 256]
ATTN_GRID = [64, 128]
DROP_GRID = [0.10, 0.25, 0.50]
LR_GRID = [1e-4, 5e-5]


class Exp:
    """Legacy Sel 9 experiment engine parameterized via C['paths']['A']."""

    IN_DIM = 1920
    BACKBONE = BACKBONE_TAG

    def __init__(self, C: dict, warmup: bool = True):
        if not HAVE_TORCH or not torch.cuda.is_available():
            fail("Exp membutuhkan PyTorch + CUDA.")
        self.C = C
        self.paths = C["paths"]
        self.A = self.paths["A"]
        self.seed = int(self.paths["SEED"])
        self.dev = torch.device("cuda")
        self.gpu = torch.cuda.get_device_name(0)
        self.LABEL = C["LABEL"]
        self.splits = C["splits"]
        self.man = C["man"]

        torch.manual_seed(self.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        self.load_bags()
        tag = self.A.tag if self.IN_DIM == 1920 else f"{self.A.tag}-{self.BACKBONE}"
        sig = dict(
            bags="|".join(f"{c}:{self.LABEL[c]}:{len(self.BAGS[c])}:{C['NH'][c]}" for c in sorted(self.BAGS)),
            split=C["SPLIT_SIG"],
            epochs=self.A.max_epoch,
            patience=self.A.patience,
            wd=self.A.wd,
            seed=self.seed,
            cap="all",
            prec=self.paths["PREC"],
            backbone=self.BACKBONE,
            prep=PREP_TAG,
            tag=tag,
            fmt=FORMAT_VER,
            focal_alpha=self.A.focal_alpha,
        )
        self.SIG = hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:12]
        self.CV_PATH = f"{self.paths['DIR_CV']}/cv_results_{self.SIG}.json"
        self.CV = json.load(open(self.CV_PATH, encoding="utf-8")) if os.path.exists(self.CV_PATH) else {}
        log(f"Tanda tangan data {self.SIG} | hasil CV tersimpan: {len(self.CV)} konfigurasi")
        self.base = dict(
            hidden=self.A.hidden,
            attn=self.A.attn,
            dropout=self.A.dropout,
            lr=self.A.lr,
            wd=self.A.wd,
            pooling=self.A.pooling,
            loss="bce",
            gamma=2.0,
            alpha=self.A.focal_alpha,
        )
        if warmup:
            self.train_model(self.base, self.splits["folds"][0]["train"], None, fixed_epochs=1, seed=self.seed)
            self.sync()

    def sync(self):
        torch.cuda.synchronize()

    def bag(self, cid: str):
        b = self.BAGS[cid]
        return b if self.storage == "gpu" else b.to(self.dev, non_blocking=True)

    def _read_bag(self, cid: str):
        return read_feature(self.C, cid)

    def load_bags(self):
        Ks = self.man.n_used.astype(int)
        need = int(Ks.sum()) * self.IN_DIM * 2 / 2**30
        head = int(Ks.max()) * 24 * 1024 / 2**30
        tot = torch.cuda.get_device_properties(0).total_memory / 2**30
        try:
            import psutil

            avail = psutil.virtual_memory().available / 2**30
        except ImportError:
            avail = 0.0
        if need + head <= 0.85 * tot:
            self.storage = "gpu"
        elif avail and need <= 0.80 * avail:
            self.storage = "cpu"
        else:
            fail(f"Seluruh fitur ({need:.1f} GB) tidak muat di VRAM ({tot:.1f} GB) maupun RAM ({avail:.1f} GB).")
        log(f"Bag dim={self.IN_DIM}: fitur {need:.1f} GB | VRAM {tot:.1f} GB -> {self.storage.upper()}")
        test_ids = set(self.splits["test"])
        self.BAGS, self.PATHS, bad = {}, {}, []
        for cid in self.man.case_id:
            try:
                d = self._read_bag(cid)
            except Exception as e:
                bad.append((cid, repr(e)[:90]))
                continue
            self.BAGS[cid] = d["feats"].to(self.dev) if self.storage == "gpu" else d["feats"]
            if cid in test_ids:
                self.PATHS[cid] = d["names"]
        if bad:
            fail(f"{len(bad)} berkas fitur hilang/rusak: {bad[:3]}")
        self.YT = {c: torch.tensor(float(self.LABEL[c]), device=self.dev) for c in self.BAGS}

    def make_loss(self, cfg: dict, train_ids):
        n = len(train_ids)
        n1 = sum(self.LABEL[c] for c in train_ids)
        n0 = n - n1
        cw = torch.tensor([n / (2 * n0), n / (2 * n1)], device=self.dev)
        bce = F.binary_cross_entropy_with_logits
        kind = cfg["loss"]
        if kind == "bce":
            return lambda lg, y: bce(lg, y)
        if kind == "wbce":
            return lambda lg, y: cw[y.long()] * bce(lg, y)
        if kind == "focal":
            g, bal = cfg["gamma"], cfg.get("alpha", "none") == "balanced"

            def fl(lg, y):
                b = bce(lg, y)
                pt = torch.exp(-b)
                return (cw[y.long()] if bal else 1.0) * ((1 - pt) ** g) * b

            return fl
        raise ValueError(kind)

    def predict(self, model, ids, return_attn: bool = False, patch_mask: dict | None = None):
        model.eval()
        lgs, attns = [], {}
        with torch.no_grad():
            for cid in ids:
                m = None if patch_mask is None else patch_mask.get(cid)
                lg, a = model(self.bag(cid), mask=m)
                lgs.append(lg)
                if return_attn and a is not None:
                    attns[cid] = a.cpu().numpy()
            p = torch.sigmoid(torch.stack(lgs)).cpu().numpy()
        y = np.array([self.LABEL[c] for c in ids])
        return (y, p, attns) if return_attn else (y, p)

    def train_model(self, cfg: dict, train_ids, val_ids=None, fixed_epochs: int | None = None, seed: int | None = None):
        if seed is None:
            seed = self.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = MILNet(self.IN_DIM, cfg["hidden"], cfg["attn"], cfg["dropout"], cfg["pooling"]).to(self.dev)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        loss_fn = self.make_loss(cfg, train_ids)
        rng = np.random.RandomState(seed)
        best, best_ep, bad, state = -1.0, 0, 0, None
        for ep in range(1, (fixed_epochs or self.A.max_epoch) + 1):
            model.train()
            for cid in rng.permutation(train_ids):
                lg, _ = model(self.bag(cid))
                loss = loss_fn(lg, self.YT[cid])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if val_ids is not None:
                yv, pv = self.predict(model, val_ids)
                auc = roc_auc_score(yv, pv)
                if auc > best:
                    best, best_ep, bad, state = auc, ep, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.A.patience:
                        break
        if val_ids is not None:
            model.load_state_dict(state)
        return model, best, best_ep

    @staticmethod
    def key(cfg: dict) -> str:
        s = cfg["loss"] + (f"-g{cfg['gamma']:g}-a{cfg.get('alpha', 'none')}" if cfg["loss"] == "focal" else "")
        return f"{s}|{cfg['pooling']}|h{cfg['hidden']}|a{cfg['attn']}|d{cfg['dropout']}|lr{cfg['lr']:g}|wd{cfg['wd']:g}"

    def run_cv(self, cfg: dict, train_missing: bool = True):
        k = self.key(cfg)
        if k in self.CV:
            return self.CV[k]
        if not train_missing:
            fail(f"Hasil CV untuk '{k}' belum ada.")
        torch.cuda.reset_peak_memory_stats()
        aucs, eps, times = [], [], []
        for f in self.splits["folds"]:
            self.sync()
            t0 = time.perf_counter()
            _, auc, ep = self.train_model(cfg, f["train"], f["val"])
            self.sync()
            times.append(time.perf_counter() - t0)
            aucs.append(float(auc))
            eps.append(int(ep))
        res = dict(
            cfg=cfg,
            fold_auc=aucs,
            best_epoch=eps,
            fold_time_s=times,
            mean_auc=float(np.mean(aucs)),
            std_auc=float(np.std(aucs, ddof=1)),
            peak_vram_mb=torch.cuda.max_memory_allocated() / 2**20,
        )
        self.CV[k] = res
        atomic_json(self.CV, self.CV_PATH, indent=1)
        log(f"{k:<70s} AUC {res['mean_auc']:.4f} ± {res['std_auc']:.4f}")
        return res

    def s1_specs(self):
        return {
            "BCE": dict(loss="bce"),
            "Class-Weighted BCE": dict(loss="wbce"),
            "Focal g=1": dict(loss="focal", gamma=1.0, alpha=self.A.focal_alpha),
            "Focal g=2": dict(loss="focal", gamma=2.0, alpha=self.A.focal_alpha),
            "Focal g=5": dict(loss="focal", gamma=5.0, alpha=self.A.focal_alpha),
        }

    def run_all(self, train_missing: bool = True):
        s1 = {n: ({**self.base, **o}, self.run_cv({**self.base, **o}, train_missing)) for n, o in self.s1_specs().items()}
        best_loss_name = max(s1, key=lambda n: s1[n][1]["mean_auc"])
        best_loss = {k: s1[best_loss_name][0][k] for k in ("loss", "gamma", "alpha")}
        tune = {}
        for h, a, d, lr in itertools.product(HIDDEN_GRID, ATTN_GRID, DROP_GRID, LR_GRID):
            cfg = {**self.base, **best_loss, "hidden": h, "attn": a, "dropout": d, "lr": lr}
            tune[self.key(cfg)] = self.run_cv(cfg, train_missing)
        best_key = max(tune, key=lambda k: tune[k]["mean_auc"])
        best_cfg = tune[best_key]["cfg"]
        s2 = {"attention": tune[best_key]}
        for pool in ("mean", "max"):
            s2[pool] = self.run_cv({**best_cfg, "pooling": pool}, train_missing)
        return s1, best_loss_name, tune, best_key, best_cfg, s2


class ExpUNI(Exp):
    """Exp subclass for 1024-d UNI features (Sel 27)."""

    IN_DIM = 1024
    BACKBONE = UNI_BACKBONE_TAG

    def _read_bag(self, cid: str):
        return read_feature_uni(self.C, cid)


def build_cv_30configs_table(cv_json_path: str | Path, s1_keys: list[str] | None = None,
                             tune_keys: list[str] | None = None, s2_keys: list[str] | None = None) -> pd.DataFrame:
    """Export per-fold results for the 30 unique configurations from cv_results_<SIG>.json (P1)."""
    cv = json.load(open(cv_json_path, encoding="utf-8"))
    if s1_keys is None or tune_keys is None or s2_keys is None:
        all_keys = list(cv.keys())
        s1_keys = [k for k in all_keys if "|attention|h256|a128|d0.25|lr0.0001|" in k][:5]
        s2_keys = [k for k in all_keys if "|mean|" in k or "|max|" in k]
        tune_keys = [k for k in all_keys if k not in set(s1_keys) and k not in set(s2_keys)]

    rows, seen = [], set()

    def _add(step_name: str, key: str):
        if key in seen or key not in cv:
            return
        seen.add(key)
        entry = cv[key]
        cfg = entry["cfg"]
        loss_lbl = cfg["loss"]
        if loss_lbl == "focal":
            loss_lbl = f"focal{int(round(cfg['gamma']))}"
        elif loss_lbl == "wbce":
            loss_lbl = "cw_bce"
        for fold_idx, (ep, auc_val) in enumerate(zip(entry["best_epoch"], entry["fold_auc"])):
            rows.append(
                {
                    "step": step_name,
                    "loss": loss_lbl,
                    "hidden": int(cfg["hidden"]),
                    "attn": int(cfg["attn"]),
                    "dropout": float(cfg["dropout"]),
                    "lr": float(cfg["lr"]),
                    "pooling": cfg["pooling"],
                    "fold": int(fold_idx),
                    "best_epoch": int(ep),
                    "val_auroc": float(auc_val),
                }
            )

    for k in s1_keys:
        _add("S1", k)
    for k in tune_keys:
        _add("tune", k)
    for k in s2_keys:
        _add("S2", k)
    return pd.DataFrame(rows)


def export_revision_artifacts(X: Exp, best_cfg: dict, fixed_epochs: int = 21,
                              seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
                              repo_root: str | Path = ".", X_uni: Exp | None = None):
    """Export P1 artifacts (manifests/patients.csv, results/*.csv, checkpoints/*.pt)."""
    root = Path(repo_root)
    (root / "manifests").mkdir(parents=True, exist_ok=True)
    (root / "results").mkdir(parents=True, exist_ok=True)
    (root / "checkpoints").mkdir(parents=True, exist_ok=True)

    # 1. manifests/patients.csv
    fold_of = {}
    for f_idx, f in enumerate(X.splits["folds"]):
        for pid in f["val"]:
            fold_of[pid] = f_idx
    pat_rows = []
    for r in X.man.itertuples():
        sp = "dev" if r.split == "train" else "holdout"
        pat_rows.append(
            {
                "patient_id": r.case_id,
                "label": int(r.y),
                "split": sp,
                "fold": fold_of.get(r.case_id, ""),
                "K": int(r.n_used),
            }
        )
    pd.DataFrame(pat_rows).to_csv(root / "manifests/patients.csv", index=False)

    # 2. results/cv_30configs_per_fold.csv
    s1, _, tune, _, _, s2 = X.run_all(train_missing=False)
    s1_k = [X.key(cfg) for cfg, _ in s1.values()]
    tune_k = list(tune.keys())
    s2_k = [X.key(r["cfg"]) for n, r in s2.items() if n != "attention"]
    cv_df = build_cv_30configs_table(X.CV_PATH, s1_k, tune_k, s2_k)
    cv_df.to_csv(root / "results/cv_30configs_per_fold.csv", index=False)

    # 3. results/oof_pred.csv (seed 42)
    oof_rows = []
    for f in X.splits["folds"]:
        model, _, _ = X.train_model(best_cfg, f["train"], f["val"], seed=42)
        _, p = X.predict(model, f["val"])
        for pid, prob in zip(f["val"], p):
            oof_rows.append({"patient_id": pid, "dense_s42": float(prob)})
    pd.DataFrame(oof_rows).sort_values("patient_id").to_csv(root / "results/oof_pred.csv", index=False)

    # 4. checkpoints + results/holdout_pred.csv
    test_ids = list(X.splits["test"])
    ho_df = pd.DataFrame({"patient_id": test_ids})
    for s in seeds:
        m, _, _ = X.train_model(best_cfg, X.splits["dev"], None, fixed_epochs=fixed_epochs, seed=s)
        torch.save(m.state_dict(), root / f"checkpoints/abmil_dense_s{s}.pt")
        _, p = X.predict(m, test_ids)
        ho_df[f"dense_s{s}"] = p

    if X_uni is not None:
        for s in seeds:
            mu, _, _ = X_uni.train_model(best_cfg, X_uni.splits["dev"], None, fixed_epochs=fixed_epochs, seed=s)
            torch.save(mu.state_dict(), root / f"checkpoints/abmil_uni_s{s}.pt")
            _, pu = X_uni.predict(mu, test_ids)
            ho_df[f"uni_s{s}"] = pu
    ho_df.to_csv(root / "results/holdout_pred.csv", index=False)
    log("Artefak P1 berhasil diekspor ke manifests/, results/, checkpoints/.")
