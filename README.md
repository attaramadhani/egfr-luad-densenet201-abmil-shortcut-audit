# Shortcut-Audited EGFR Mutation Prediction from Lung Adenocarcinoma Slides Using Frozen DenseNet201

Code, manifests, configuration, and revision audit scripts for the manuscript *"Shortcut-Audited EGFR Mutation Prediction from Lung Adenocarcinoma Slides Using Frozen DenseNet201"* (Setiawan, Romadhoni, Alfaini, Putri, Ramadhani; submitted to the *International Journal of Intelligent Engineering and Systems*, Paper ID **20267960**).

Repository: <https://github.com/attaramadhani/egfr-luad-densenet201-abmil-shortcut-audit>

## Overview

The pipeline predicts *EGFR* mutation status (Mutant vs Wild-Type) from H&E whole-slide images (WSIs) of TCGA-LUAD using a **frozen ImageNet DenseNet201** patch encoder (`1,920`-d, fp16) and an **Attention-Based Multiple Instance Learning (ABMIL)** head (`525,058` trainable parameters). Rather than claiming state-of-the-art accuracy, this repository focuses on **leakage-controlled evaluation** and **shortcut auditing** against tissue source site (TSS) and patch count ($K$), alongside a paired pathology foundation model comparator (**UNI**, `1,024`-d).

## Hasil di Naskah → Skrip → File Output

| Hasil di Naskah / Reviewer Item | Skrip / Fungsi | File Output |
|---|---|---|
| **R1.1** Nested CV (selection-free inner S1 → tuning → S2 + outer evaluation) | [`revision/egfr_revision_training.py`](revision/egfr_revision_training.py):: `nested_cv` + [`revision/hooks.py`](revision/hooks.py) | `hasil_revisi/nested/nested_summary.json`, `nested_outer.csv`, `nested_history.csv`, `nested_oof_pred.csv` |
| **R1.2** Reproducible preprocessing, model, and training parameters + software versions | [`config.yaml`](config.yaml), [`src/io_utils.py`](src/io_utils.py):: `write_software_versions` | `config.yaml`, `hasil_revisi/software_versions.json` |
| **R1.3** Site × class table, in-fold shortcut baselines, paired CI, within-mixed-site AUROC | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `site_table`, `r13_baselines`, `within_mixed_site` | `hasil_revisi/R1_3_site_by_class.csv`, `R1_3_unseen_sites.csv`, `R1_3_within_mixed_site.csv`, `results/baselines_pred.csv`, `hasil_revisi/ringkasan.txt` |
| **R1.4** Adjusted OOF logistic regression (logit score + log10 K + site logit) & diagnostics | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `r14_adjusted` | `hasil_revisi/R1_4_adjusted_regression.csv`, `hasil_revisi/ringkasan.txt` |
| **R1.5** Greedy matching (`1:1`, `1:2`) + balance + matched-set paired CI; Fixed-$K$ ($K=2000$) MC vs seed variance | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `r15_matching`, `r15_fixedk_variance`, `r15_explain_oof_drop`; [`revision/egfr_revision_training.py`](revision/egfr_revision_training.py):: `fixed_k_inference` | `hasil_revisi/R1_5_matching.csv`, `results/matching_sets.csv`, `hasil_revisi/R1_5_fixedk_variance.csv`, `R1_5_fixedk_per_run.csv`, `R1_5_fixedk_shift.csv` |
| **R1.6** Five-seed hold-out AUROC (seeds 42–46) & **Fig. 3** (mean, min–max whiskers, per-seed points) | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py), [`src/plots.py`](src/plots.py) | `hasil_revisi/R1_6_per_seed_holdout.csv`, `hasil_revisi/Fig3_revised.png` |
| **R1.7** Two-sided AUROC tests (DeLong, exact Mann–Whitney, two-sided permutation $B=20{,}000$, stratified bootstrap CI) | [`src/evaluate.py`](src/evaluate.py):: `perm_test_auc`, `boot_ci`; [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `r17_tests` | `hasil_revisi/R1_7_tests.json` |
| **R1.8** Full public repository artifacts (manifests, 30-config CV table, predictions, checkpoints) | [`src/train.py`](src/train.py):: `export_revision_artifacts` | `manifests/{cases,labels,exclusions,patients}.csv`, `results/{cv_30configs_per_fold,oof_pred,holdout_pred,baselines_pred,matching_sets,uni_oof_pred}.csv`, `checkpoints/abmil_*.pt` |
| **R2.3** Case-selection sensitivity (WT trimming + optional random WT cohort) | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `r23_trimming`; [`revision/egfr_revision_training.py`](revision/egfr_revision_training.py):: `random_wt_cohort` | `hasil_revisi/R2_3_trimming.csv` |
| **R2.4** Reproducible EGFR labels & variant classes from cBioPortal + GDC exclusion audit | [`src/labels.py`](src/labels.py) | `manifests/labels.csv`, `manifests/exclusions.csv`, `manifests/cases.csv`, `manifests/labels_metadata.json` |
| **R2.5** Paired UNI vs DenseNet201 comparison (5 seeds hold-out + identical 5-fold OOF) | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `r25_backbones`; [`notebooks/02_revisi_ijies.ipynb`](notebooks/02_revisi_ijies.ipynb) | `hasil_revisi/R2_5_backbone_per_seed.csv`, `results/uni_oof_pred.csv` |
| **R2.6** Controlled high-attention patch removal vs random patch removal (no retraining) | [`src/abmil.py`](src/abmil.py):: `MILNet(mask=...)`; [`revision/egfr_revision_training.py`](revision/egfr_revision_training.py):: `region_removal` | `hasil_revisi/region_removal/summary.csv`, `hasil_revisi/region_removal/per_slide.csv` |

## Repository Structure

```text
config.yaml                  # Unified configuration for preprocessing, encoder, ABMIL, tuning, and revision
src/
  __init__.py
  io_utils.py                # Config loader, software version logger, ZIP patch reader
  preprocessing.py           # Catalogue loader, patient-level StratifiedKFold splits, ZIP scanner
  features.py                # DenseNet201 (1920-d) & UNI (1024-d) fp16 feature extraction & validation
  abmil.py                   # MILNet (525,058 params) with optional mask support before softmax
  train.py                   # Exp / ExpUNI experiment engine and P1 artifact exporter
  evaluate.py                # DeLong, Clopper-Pearson, stratified bootstrap CI, two-sided permutation test
  labels.py                  # cBioPortal + GDC API manifest generator (labels, exclusions, cases)
  plots.py                   # Fig3_revised.png (300 dpi, min-max whiskers + per-seed scatter)
revision/
  egfr_revision_stats.py     # CPU statistical audit script (R1.3–R1.7, R2.3, R2.5)
  egfr_revision_training.py  # GPU revision experiments (nested_cv with resume, region_removal, fixed_k)
  hooks.py                   # Adapter connecting egfr_revision_training.py to src/train.Exp
notebooks/
  01_pipeline_utama.ipynb    # RunPod runner: env, gerbang Fase 1, ekspor P1/P2/P7, UNI (P10)
  02_revisi_ijies.ipynb      # RunPod runner: P5, statistik, Fig. 3, P11, P3
manifests/                   # cases.csv, labels.csv, exclusions.csv, patients.csv, labels_metadata.json, reference_params.npz
results/                     # Exported prediction CSVs, 30-config CV table, baselines, matching sets
checkpoints/                 # Lightweight ABMIL state_dicts (~2 MB each; no WSI/patch/UNI weights)
hasil_revisi/                # Revision CSV/JSON/PNG outputs
tests/                       # Unit tests (ABMIL equivalence, P7 perm/boot, P4/P5, P8 plots, P3/P11)
```

### Notes on Manifests & Macenko Reference (P2, P5, P9)
* **`manifests/labels.csv`** (566 sequenced TCGA-LUAD patients from cBioPortal) includes `in_cohort` and `split` (`dev` / `holdout`). For the 50 cohort Mutants, variant classes are **32** `a_sensitising` (dev 26, hold-out 6), **6** `b_other_tki` (dev 6, hold-out 0), and **12** `c_other` (dev 8, hold-out 4).
* **`manifests/reference_params.npz`** stores the exact Macenko reference matrices (`HE` 3×2 and `maxC` 2) used in preprocessing (**Opsi A**). The original `.npz` file did not record the 10 reference slide barcodes (`reference_slides` is noted as not stored; optional verification script: [`scripts/check_macenko_reference.py`](scripts/check_macenko_reference.py)).
* **`config.yaml`** documents the exact preprocessing filters (`PRE_MASK_MIN=0.50`, `MIN_TISSUE=0.70`, `BLUR_THRESHOLD=100.0`) and Sel 35 matching rules (`order_primary=ascending_K`, `order_sensitivity=random`, `seed=42`, `caliper_sd=null`, `replace=false`).

## How to Run

### 1. Local CPU Verification & Label Manifests
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/labels.py --cohort_csv manifests/patients.csv --out_dir manifests
```

### 2. RunPod (A100 SXM 80 GB) — semua eksperimen GPU

Data yang dibutuhkan hanya fitur `.pt` dan cache hasil lama (±70 GB). ZIP patch tidak disalin: katalog
dibaca dari `zip_index.csv` (mode "fitur saja", lihat `scripts/make_zip_index.py`).

```bash
bash scripts/runpod_setup.sh                 # clone, pip install, rclone, pytest
rclone config                                # buat remote "gdrive" (login akun Drive)
bash scripts/runpod_sync_data.sh             # Drive -> /workspace/data  (atau --from-source)
python scripts/run_stage.py --stage env
python scripts/run_stage.py --stage gate     # WAJIB lulus: hold-out 0,713, OOF 0,774, 525.058 parameter, tanpa ties
python scripts/run_stage.py --stage export_dense
python scripts/run_stage.py --stage export_uni
python scripts/run_stage.py --stage p5
cp revision/fig3_bars_TEMPLATE.csv hasil_revisi/fig3_bars.csv   # isi & verifikasi dari Fig. 3 naskah lama
python scripts/run_stage.py --stage stats
python scripts/run_stage.py --stage p11
python scripts/run_stage.py --stage p3_smoke
nohup python scripts/run_stage.py --stage p3 > hasil_revisi/logs/p3.out 2>&1 &   # ±10 jam, auto-resume
bash scripts/runpod_backup_results.sh        # cadangkan ke Drive sebelum pod dihapus
```

Status tiap tahap: `hasil_revisi/stage_status.json`. Notebook `notebooks/01_*.ipynb` dan `02_*.ipynb` memanggil tahap yang sama.

## Citation

See [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

## License

Code is released under the [MIT License](LICENSE). Whole-slide images belong to TCGA-LUAD (GDC Data Portal), and UNI weights are governed by MahmoodLab's CC-BY-NC-ND 4.0 license and are not redistributed here. This software is for research use only.
