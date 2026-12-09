"""Figure 3 (revised) plotting script for IJIES 20267960 (P8).

Renders the 5-seed hold-out bar with explicit min-max whiskers, individual seed
points, and "mean (range min-max)" annotation per Pak Yudi's P8 specification.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_fig3_revised(
    per_seed_csv: str | Path,
    out_path: str | Path = "hasil_revisi/Fig3_revised.png",
    nested_cv_auc: float | None = None,
    summary_bars: list[tuple[str, float]] | None = None,
    bars_csv: str | Path | None = "hasil_revisi/fig3_bars.csv",
) -> Path:
    df = pd.read_csv(per_seed_csv)
    col = "holdout_AUROC" if "holdout_AUROC" in df.columns else "auc_holdout"
    v = np.asarray(df[col].values, dtype=float)
    if len(v) == 0:
        raise ValueError(f"Tidak ada nilai AUROC di {per_seed_csv}")

    if summary_bars is None:
        if bars_csv is None or not Path(bars_csv).exists():
            raise FileNotFoundError(
                "Batang lain Fig. 3 harus dibaca dari file, bukan ditulis di kode. Salin "
                "revision/fig3_bars_TEMPLATE.csv ke hasil_revisi/fig3_bars.csv, isi label & nilai PERSIS "
                "seperti Fig. 3 di naskah lama (kolom verified=1 setelah dicek), lalu jalankan ulang.")
        bars = pd.read_csv(bars_csv)
        if "verified" in bars.columns and not bars.verified.astype(int).eq(1).all():
            raise ValueError(f"{bars_csv}: masih ada baris verified=0. Cocokkan dulu dengan Fig. 3 naskah lama.")
        summary_bars = []
        for r in bars.itertuples():
            lbl = str(r.label).replace("\\n", "\n")
            if str(getattr(r, "kind", "")) == "five_seed":
                summary_bars.append((lbl, float(v.mean())))   # nilai diambil dari R1_6_per_seed_holdout.csv
            else:
                summary_bars.append((lbl, float(r.value)))

    labels = [b[0] for b in summary_bars]
    values = [b[1] for b in summary_bars]
    x5 = next((i for i, lbl in enumerate(labels) if "5 seeds" in lbl or "5 seed" in lbl), None)
    if x5 is None:
        raise ValueError("Tidak ada batang 5-seed (label harus memuat '5 seeds' atau kind=five_seed).")

    if nested_cv_auc is not None:
        labels.insert(2, "Nested CV\n(outer OOF)")
        values.insert(2, float(nested_cv_auc))
        if x5 >= 2:
            x5 += 1

    fig, ax = plt.subplots(figsize=(max(8.5, 1.15 * len(labels)), 5.0))
    xs = np.arange(len(labels))
    for i, (lbl, val) in enumerate(zip(labels, values)):
        if i == x5:
            continue
        color = "#d9d9d9" if "Baseline" in lbl else "#e8eef5"
        ax.bar(i, val, color=color, edgecolor="black", linewidth=0.9, width=0.62)
        ax.text(i, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    # Batang 5-seed: mean + whisker min-maks + titik per seed + teks (sesuai P8)
    m = float(v.mean())
    ax.bar(x5, m, color="white", edgecolor="black", linewidth=1.1, width=0.62)
    ax.errorbar(x5, m, yerr=[[m - v.min()], [v.max() - m]], fmt="none", ecolor="black", capsize=4, elinewidth=1.1)
    offsets = np.linspace(-0.12, 0.12, len(v)) if len(v) > 1 else np.array([0.0])
    ax.scatter(np.full(len(v), x5) + offsets, v, s=14, color="black", zorder=3)
    ax.text(x5, v.max() + 0.02, f"{m:.3f}\n(range {v.min():.3f}–{v.max():.3f})", ha="center", va="bottom", fontsize=7.5)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.9, label="Chance (0.50)")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("AUROC", fontsize=10)
    ax.set_ylim(0.40, min(1.02, max(max(values), float(v.max())) + 0.12))
    ax.set_title("EGFR Mutation Prediction (DenseNet201 + ABMIL): Selection, Hold-out & Shortcut Baselines", fontsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description="Generate Fig3_revised.png (P8)")
    ap.add_argument("--per_seed_csv", default="hasil_revisi/R1_6_per_seed_holdout.csv")
    ap.add_argument("--out_path", default="hasil_revisi/Fig3_revised.png")
    ap.add_argument("--bars_csv", default="hasil_revisi/fig3_bars.csv")
    ap.add_argument("--nested_cv_auc", type=float, default=None)
    args = ap.parse_args()
    out = plot_fig3_revised(args.per_seed_csv, args.out_path, nested_cv_auc=args.nested_cv_auc, bars_csv=args.bars_csv)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
