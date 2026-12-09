"""I/O utilities, configuration loader, software version logger, and ZIP patch reader."""
from __future__ import annotations

import io
import json
import os
import re
import struct
import sys
import time
import zipfile
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CASE_RE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", re.I)

try:
    import cv2

    cv2.setNumThreads(1)

    def decode_png(raw: bytes):
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        return None if im is None else im[:, :, ::-1]  # BGR -> RGB

except ImportError:
    from PIL import Image

    def decode_png(raw: bytes):
        return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fail(msg: str):
    raise RuntimeError("\nERROR: " + msg)


def atomic_json(obj, path: str, **kw):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, **kw)
    os.replace(tmp, path)


def cid_of(text):
    m = CASE_RE.search(str(text))
    return m.group(0).upper() if m else None


def lab_of(s):
    s = str(s).strip().lower()
    return 1 if s.startswith("mut") else (0 if s.startswith("wild") else None)


def pread_full(fd: int, n: int, off: int) -> bytes:
    out, got = [], 0
    while got < n:
        b = os.pread(fd, n - got, off + got)
        if not b:
            break
        out.append(b)
        got += len(b)
    return b"".join(out)


def read_member(fd: int, fname: str, off: int, csz: int, ctype: int) -> bytes:
    """Read 1 zip member via os.pread (thread-safe across threads)."""
    guess = 30 + len(fname.encode("utf-8")) + 256
    buf = pread_full(fd, guess + csz, off)
    if len(buf) < 30 or buf[:4] != b"PK\x03\x04":
        raise OSError(f"header lokal zip tidak valid: {fname}")
    fnlen, exlen = struct.unpack("<HH", buf[26:30])
    start = 30 + fnlen + exlen
    if len(buf) < start + csz:
        buf = pread_full(fd, start + csz, off)
    raw = buf[start : start + csz]
    if len(raw) != csz:
        raise OSError(f"data terpotong: {fname}")
    if ctype == zipfile.ZIP_STORED:
        return raw
    if ctype == zipfile.ZIP_DEFLATED:
        return zlib.decompress(raw, -15)
    raise NotImplementedError(f"metode kompresi zip {ctype} belum didukung")


def fetch_patch(fd: int, fname: str, off: int, csz: int, ctype: int) -> np.ndarray:
    img = decode_png(read_member(fd, fname, off, csz, ctype))
    if img is None or img.shape != (224, 224, 3):
        raise ValueError(f"patch tidak valid / bukan 224x224x3 (proposal: tanpa resize): {fname}")
    return img


# ---------------------------------------------------------------------------
# YAML config loader (prefers PyYAML; minimal stdlib fallback for local tests)
# ---------------------------------------------------------------------------
def _strip_yaml_comment(line: str) -> str:
    in_sq = False
    in_dq = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_dq:
            in_sq = not in_sq
        elif ch == '"' and not in_sq:
            in_dq = not in_dq
        elif ch == "#" and not in_sq and not in_dq:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_scalar(val: str):
    v = val.strip()
    if v in ("true", "True"):
        return True
    if v in ("false", "False"):
        return False
    if v in ("null", "~", "None"):
        return None
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        return v[1:-1]
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        return [_parse_scalar(x) for x in inner.split(",")] if inner else []
    if v.startswith("{") and v.endswith("}"):
        out = {}
        inner = v[1:-1].strip()
        if inner:
            for item in inner.split(","):
                k, sub = item.split(":", 1)
                out[k.strip()] = _parse_scalar(sub)
        return out
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def _minimal_yaml_load(text: str) -> dict:
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    for raw in text.splitlines():
        cleaned = _strip_yaml_comment(raw)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.lstrip(" ")
        if ":" not in stripped:
            continue
        k, rest = stripped.split(":", 1)
        k = k.strip()
        rest = rest.strip()
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if rest == "":
            sub: dict = {}
            parent[k] = sub
            stack.append((indent, sub))
        else:
            parent[k] = _parse_scalar(rest)
    return root


def load_config(path: str | Path | None = None) -> dict:
    """Load config.yaml using PyYAML (or minimal stdlib fallback if PyYAML absent)."""
    if path is None:
        path = Path(__file__).resolve().parent.parent / "config.yaml"
    else:
        path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    try:
        import yaml

        return yaml.safe_load(text)
    except ImportError:
        return _minimal_yaml_load(text)


def config_to_runtime_args(cfg: dict, data_root: str | None = None, work_dir: str | None = None,
                           confirm_holdout: bool = False, reeval_test: bool = False) -> SimpleNamespace:
    """Build runtime namespace A compatible with legacy notebook functions from config.yaml."""
    opt = cfg.get("optim", {})
    ab = cfg.get("abmil", {})
    enc = cfg.get("encoder", {})
    tun = cfg.get("tuning", {})
    paths = cfg.get("paths", {})
    return SimpleNamespace(
        confirm_holdout=confirm_holdout,
        reeval_test=reeval_test,
        data_root=data_root or paths.get("data_root") or None,
        work_dir=work_dir or paths.get("work_dir", "/content/drive/MyDrive/EGFR_DenseNet201_ABMIL_py"),
        zip_subdir=paths.get("zip_subdir") or None,
        tissue_summary=paths.get("tissue_summary") or None,
        patch_summary=paths.get("patch_summary") or None,
        fp32=not bool(enc.get("fp16", True)),
        extract_batch=int(paths.get("extract_batch", 128)),
        workers=int(paths.get("workers", 3)),
        io_threads=int(paths.get("io_threads", 12)),
        scan_threads=int(paths.get("scan_threads", 1)),
        skip_verify=bool(paths.get("skip_verify", False)),
        max_epoch=int(opt.get("max_epochs", 50)),
        patience=int(opt.get("patience", 10)),
        wd=float(opt.get("weight_decay", 1e-5)),
        lr=float(opt.get("lr", 1e-4)),
        focal_alpha=str(tun.get("focal_alpha", "none")),
        hidden=int(ab.get("hidden", 256)),
        attn=int(ab.get("attn", 128)),
        dropout=float(ab.get("dropout", 0.25)),
        pooling=str(ab.get("pooling", "attention")),
        final_epochs=int(opt.get("final_epochs", 21)),
        seed=int(cfg.get("seed", 42)),
        tag=str(paths.get("tag", "v3")),
        skip_count_check=False,
    )


def write_software_versions(out_path: str | Path = "hasil_revisi/software_versions.json") -> dict:
    """Record software versions (P2) without crashing if optional libs are absent locally."""
    def _ver(mod_name: str) -> str:
        try:
            mod = __import__(mod_name)
            return getattr(mod, "__version__", "unknown")
        except Exception:
            return "not_installed"

    versions = {
        "python": sys.version.split()[0],
        "torch": _ver("torch"),
        "sklearn": _ver("sklearn"),
        "numpy": _ver("numpy"),
        "scipy": _ver("scipy"),
        "openslide": _ver("openslide"),
    }
    atomic_json(versions, str(out_path), indent=1)
    return versions
