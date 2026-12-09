"""Patch feature extraction and validation for DenseNet201 and UNI (Sel 6, 7, 25, 26)."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .io_utils import fail, fetch_patch, log

try:
    import torch
    import torch.nn as nn
    import torch.utils.data as tud
    import torchvision

    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

BACKBONE_TAG = "densenet201_imagenet1k_v1"
UNI_BACKBONE_TAG = "uni-vitl16"
PREP_TAG = "imagenet-meanstd_noresize_v2"
FORMAT_VER = 2


def feat_path(C: dict, cid: str) -> str:
    return f"{C['paths']['DIR_FEATFILES']}/{cid}_{C['NH'][cid]}.pt"


def feat_path_uni(C: dict, cid: str) -> str:
    return f"{C['paths']['DIR_FEATFILES_UNI']}/{cid}_{C['NH'][cid]}.pt"


def read_feature(C: dict, cid: str) -> dict:
    """Load & strictly validate 1 DenseNet201 feature file (Sel 6)."""
    if not HAVE_TORCH:
        fail("PyTorch tidak ditemukan.")
    paths = C["paths"]
    d = torch.load(feat_path(C, cid), map_location="cpu", weights_only=True)
    f, m = d["feats"], d["meta"]
    ok = (
        d["case_id"] == cid
        and d["label"] == int(C["LABEL"][cid])
        and d["zip"] == C["zip_of"][cid]
        and m.get("fmt") == FORMAT_VER
        and m["backbone"] == BACKBONE_TAG
        and m["prep"] == PREP_TAG
        and m["prec"] == paths["PREC"]
        and m["names_hash"] == C["NH"][cid]
        and m["cap"] == "all"
        and f.ndim == 2
        and f.shape[1] == 1920
        and len(d["names"]) == len(f) == int(C["N_USED"][cid])
        and hashlib.md5("\n".join(d["names"]).encode()).hexdigest()[:10] == C["NH"][cid]
        and bool(torch.isfinite(f.float()).all())
    )
    if not ok:
        raise ValueError("isi/metadata tidak cocok dengan inventaris")
    return d


def read_feature_uni(C: dict, cid: str) -> dict:
    """Load & validate 1 UNI feature file (Sel 26)."""
    if not HAVE_TORCH:
        fail("PyTorch tidak ditemukan.")
    paths = C["paths"]
    d = torch.load(feat_path_uni(C, cid), map_location="cpu", weights_only=True)
    f, m = d["feats"], d["meta"]
    ok = (
        d["case_id"] == cid
        and d["label"] == int(C["LABEL"][cid])
        and m["backbone"] == UNI_BACKBONE_TAG
        and m["prep"] == PREP_TAG
        and m["prec"] == paths["PREC"]
        and m["names_hash"] == C["NH"][cid]
        and f.ndim == 2
        and f.shape[1] == 1024
        and len(d["names"]) == len(f) == int(C["N_USED"][cid])
        and hashlib.md5("\n".join(d["names"]).encode()).hexdigest()[:10] == C["NH"][cid]
        and bool(torch.isfinite(f.float()).all())
    )
    if not ok:
        raise ValueError("isi/metadata fitur UNI tidak cocok dengan inventaris")
    return d


if HAVE_TORCH:

    class BatchDS(tud.Dataset):
        """One item = one batch of patches from one WSI read via pread + ThreadPool."""

        def __init__(self, plan, zips, sels, io_threads):
            self.plan, self.zips, self.sels, self.io_threads = plan, zips, sels, io_threads
            self._pool, self._fds = None, {}

        def __len__(self):
            return len(self.plan)

        def _fd(self, k):
            if k not in self._fds:
                for old in list(self._fds):
                    os.close(self._fds.pop(old))
                self._fds[k] = os.open(self.zips[k], os.O_RDONLY)
            return self._fds[k]

        def _drop(self, k):
            fd = self._fds.pop(k, None)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass

        def __getitem__(self, i):
            k, s, e, _ = self.plan[i]
            names, offs, csz, ct = self.sels[k]
            if self._pool is None:
                self._pool = ThreadPoolExecutor(self.io_threads)
            err = None
            for attempt in range(4):
                try:
                    fd = self._fd(k)
                    out = np.empty((e - s, 224, 224, 3), np.uint8)

                    def work(j):
                        out[j - s] = fetch_patch(fd, names[j], int(offs[j]), int(csz[j]), int(ct[j]))

                    list(self._pool.map(work, range(s, e)))
                    return torch.from_numpy(out)
                except (OSError, zlib.error) as ex:
                    err = ex
                    self._drop(k)
                    time.sleep(3 * (attempt + 1))
            raise RuntimeError(f"Gagal membaca {self.zips[k]}: {err}")


def build_densenet201_backbone(device):
    net = torchvision.models.densenet201(weights=torchvision.models.DenseNet201_Weights.IMAGENET1K_V1)
    net.classifier = nn.Identity()
    net = net.to(device).eval().to(memory_format=torch.channels_last)
    for p in net.parameters():
        p.requires_grad = False
    return net


def build_uni_backbone(hf_token: str | None = None):
    import timm
    from huggingface_hub import login

    tok = hf_token or os.environ.get("HF_TOKEN")
    if not tok:
        try:
            from google.colab import userdata

            tok = userdata.get("HF_TOKEN")
        except Exception:
            tok = None
    if not tok:
        fail("HF_TOKEN tidak ditemukan.")
    login(token=tok)
    return timm.create_model("hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True)


def stage_extract(C: dict):
    if not HAVE_TORCH or not torch.cuda.is_available():
        fail("Ekstraksi fitur butuh PyTorch + CUDA.")
    paths = C["paths"]
    A = paths["A"]
    seed = paths["SEED"]
    LABEL, NH, man, zip_of = C["LABEL"], C["NH"], C["man"], C["zip_of"]
    tim_path = f"{paths['DIR_FEAT']}/timings_extraction_{paths['CAP_TAG']}_{paths['PREC']}.csv"
    rows = pd.read_csv(tim_path).to_dict("records") if os.path.exists(tim_path) else []
    have = [c for c in man.case_id if os.path.exists(feat_path(C, c))]
    if have and not A.skip_verify:
        def _chk(c):
            try:
                read_feature(C, c)
                return c, None
            except Exception as e:
                return c, repr(e)[:90]

        with ThreadPoolExecutor(4) as ex:
            res = list(ex.map(_chk, have))
        for c, e in [r for r in res if r[1]]:
            os.replace(feat_path(C, c), feat_path(C, c) + ".bad")
            log(f"  fitur {c} tidak valid -> dikarantina (.bad): {e}")

    todo = [c for c in man.case_id if not os.path.exists(feat_path(C, c))]
    log(f"{len(man) - len(todo)} WSI sudah punya fitur, {len(todo)} akan diproses")
    if not todo:
        return

    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name(0)
    sels = {}
    for c in todo:
        p = f"{paths['DIR_PATCHLIST']}/{c}.json.gz"
        with gzip.open(p, "rt") as f:
            d = json.load(f)
        sels[c] = d
    zips = [f"{paths['ZIP_DIR']}/{sels[c]['zip']}" for c in todo]
    sel_arr = [
        (sels[c]["names"], np.asarray(sels[c]["offs"], np.int64), np.asarray(sels[c]["csz"], np.int64), np.asarray(sels[c]["ctype"], np.int64))
        for c in todo
    ]
    plan = []
    for k, c in enumerate(todo):
        n = len(sels[c]["names"])
        for s in range(0, n, A.extract_batch):
            plan.append((k, s, min(s + A.extract_batch, n), s + A.extract_batch >= n))

    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    net = build_densenet201_backbone(dev)
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255.0
    std_t = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255.0
    amp = not A.fp32

    def embed(xb):
        x = ((xb.permute(0, 3, 1, 2).float() - mean_t) / std_t).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            return net(x)

    ds = BatchDS(plan, zips, sel_arr, A.io_threads)
    loader = tud.DataLoader(ds, batch_size=None, shuffle=False, num_workers=max(1, A.workers), prefetch_factor=3, pin_memory=True)
    with torch.no_grad():
        embed(torch.zeros(A.extract_batch, 224, 224, 3, dtype=torch.uint8, device=dev))
        torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    buf, t_gpu, t_wait, n_done = [], 0.0, 0.0, 0
    torch.cuda.reset_peak_memory_stats()
    wsi_t0 = time.perf_counter()
    it = iter(loader)
    for k, s, e, is_last in plan:
        t0 = time.perf_counter()
        xb = next(it)
        t_wait += time.perf_counter() - t0
        xb = xb.to(dev, non_blocking=True)
        with torch.no_grad():
            ev0.record()
            out = embed(xb)
            ev1.record()
            ev1.synchronize()
        t_gpu += ev0.elapsed_time(ev1) / 1000.0
        buf.append(out.half().cpu())
        if not is_last:
            continue
        cid = todo[k]
        feats = torch.cat(buf)
        buf = []
        n_used = len(sel_arr[k][0])
        vram = torch.cuda.max_memory_allocated() / 2**20
        t_wall = time.perf_counter() - wsi_t0
        t1 = time.perf_counter()
        tmp = feat_path(C, cid) + ".tmp"
        torch.save(
            {
                "case_id": cid,
                "label": int(LABEL[cid]),
                "zip": zip_of[cid],
                "n_total": int(sels[cid]["n_total"]),
                "names": sels[cid]["names"],
                "feats": feats,
                "meta": dict(
                    fmt=FORMAT_VER,
                    backbone=BACKBONE_TAG,
                    prep=PREP_TAG,
                    prec=paths["PREC"],
                    names_hash=NH[cid],
                    cap="all",
                    seed=seed,
                ),
            },
            tmp,
        )
        os.replace(tmp, feat_path(C, cid))
        t_save = time.perf_counter() - t1
        n_done += 1
        rows.append(
            dict(
                case_id=cid,
                n_total=int(sels[cid]["n_total"]),
                n_used=n_used,
                t_gpu_s=t_gpu,
                t_wait_s=t_wait,
                t_wall_s=t_wall,
                t_save_s=t_save,
                peak_vram_mb=vram,
                gpu=gpu,
                prec=paths["PREC"],
            )
        )
        pd.DataFrame(rows).to_csv(tim_path, index=False)
        t_gpu = t_wait = 0.0
        torch.cuda.reset_peak_memory_stats()
        wsi_t0 = time.perf_counter()
    del net, loader
    torch.cuda.empty_cache()
    log("Ekstraksi fitur selesai.")
