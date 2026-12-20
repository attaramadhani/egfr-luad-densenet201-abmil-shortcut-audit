# Shortcut-Audited EGFR Mutation Prediction from Lung Adenocarcinoma Slides Using Frozen DenseNet201

Code, manifests, configuration, and revision audit scripts for the manuscript *"Shortcut-Audited EGFR Mutation Prediction from Lung Adenocarcinoma Slides Using Frozen DenseNet201"* (Setiawan, Tri Hida, Romadhoni, Alfaini, Putri; submitted to the *International Journal of Intelligent Engineering and Systems*, Paper ID **20267960**).

Repository: <https://github.com/attaramadhani/egfr-luad-densenet201-abmil-shortcut-audit>  
Zenodo Concept DOI (latest version): <https://doi.org/10.5281/zenodo.25075239>  
Latest Published Release: **v1.1.1** — <https://doi.org/10.5281/zenodo.25448026> *(previous release **v1.1.0**: <https://doi.org/10.5281/zenodo.25075240>)*

## Authors & Affiliations

- **Wahyudi Setiawan** (Corresponding author: `wsetiawan@trunojoyo.ac.id`, ORCID: [0000-0003-0068-1443](https://orcid.org/0000-0003-0068-1443)) — *Department of Information Systems, Universitas Trunojoyo Madura, Bangkalan, Indonesia*
- **Attala Alif Ramadhani Tri Hida** (ORCID: [0009-0009-3006-5482](https://orcid.org/0009-0009-3006-5482)) — *Department of Information Systems, Universitas Trunojoyo Madura, Bangkalan, Indonesia*
- **Natasya Haidar Romadhoni** (ORCID: [0009-0001-7852-0925](https://orcid.org/0009-0001-7852-0925)) — *Department of Information Systems, Universitas Trunojoyo Madura, Bangkalan, Indonesia*
- **Muhammad Fajri Alfaini** (ORCID: [0009-0000-4390-3865](https://orcid.org/0009-0000-4390-3865)) — *Department of Information Systems, Universitas Trunojoyo Madura, Bangkalan, Indonesia*
- **Deka Miftalia Anugrah Putri** — *Laboratorium Histologi–Patologi Anatomi, Faculty of Medicine, Universitas Negeri Malang, Indonesia*

## Overview

The pipeline predicts *EGFR* mutation status (Mutant vs Wild-Type) from H&E whole-slide images (WSIs) of TCGA-LUAD using a **frozen ImageNet DenseNet201** patch encoder (`1,920`-d, fp16) and an **Attention-Based Multiple Instance Learning (ABMIL)** head (`525,058` trainable parameters). Rather than claiming state-of-the-art accuracy, this repository focuses on **leakage-controlled evaluation** and **shortcut auditing** against tissue source site (TSS) and patch count ($K$), alongside a paired pathology foundation model comparator (**UNI**, `1,024`-d).

## Hasil di Naskah → Skrip → File Output

| Hasil di Naskah / Reviewer Item | Skrip / Fungsi | File Output |
|---|---|---|
| **R1.1** Nested CV (selection-free inner S1 → tuning → S2 + outer evaluation) | [`revision/egfr_revision_training.py`](revision/egfr_revision_training.py):: `nested_cv` + [`revision/hooks.py`](revision/hooks.py) | `hasil_revisi/nested/nested_summary.json`, `nested_outer.csv`, `nested_history.csv`, `nested_oof_pred.csv` |
| **R1.2** Reproducible preprocessing, model, and training parameters + software versions | [`config.yaml`](config.yaml), [`src/io_utils.py`](src/io_utils.py):: `write_software_versions` | `config.yaml`, `hasil_revisi/software_versions.json` |
| **R1.3** Site × class table, in-fold shortcut baselines (12-dec tie-safe), paired CI, within-mixed-site AUROC, **Fig. 4** | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `site_table`, `r13_baselines`, `within_mixed_site`; [`src/plots.py`](src/plots.py):: `plot_fig4_revised` | `hasil_revisi/R1_3_site_by_class.csv`, `R1_3_unseen_sites.csv`, `R1_3_within_mixed_site.csv`, `results/colab_original/baselines_pred.csv`, `hasil_revisi/Fig4_revised.png`, `hasil_revisi/ringkasan.txt` |
| **R1.4** Adjusted OOF logistic regression (logit score + log10 K + site logit) & diagnostics | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `r14_adjusted` | `hasil_revisi/R1_4_adjusted_regression.csv`, `hasil_revisi/ringkasan.txt` |
| **R1.5** Greedy matching (`1:1`, `1:2`) + balance + matched-set paired CI + Table 5 stratified CIs; Fixed-$K$ ($K=2000$) MC vs seed variance | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `r15_matching`, `r15_fixedk_variance`, `r15_explain_oof_drop`; [`revision/egfr_revision_training.py`](revision/egfr_revision_training.py):: `fixed_k_inference` | `hasil_revisi/R1_5_matching.csv`, `hasil_revisi/R1_5_table5_stratified_ci.csv`, `hasil_revisi/matching_sets.csv`, `hasil_revisi/R1_5_fixedk_variance.csv`, `R1_5_fixedk_per_run.csv`, `R1_5_fixedk_shift.csv`, `results/fixedk_pred.csv`, `results/fullbag_oof_seeds.csv` |
| **R1.6** Five-seed hold-out AUROC (seeds 42–46) & **Fig. 3** (mean, min–max whiskers, per-seed points) | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py), [`src/plots.py`](src/plots.py) | `hasil_revisi/R1_6_per_seed_holdout.csv`, `hasil_revisi/Fig3_revised.png` |
| **R1.7** Two-sided AUROC tests (DeLong, exact Mann–Whitney, two-sided permutation $B=20{,}000$, stratified bootstrap CI) | [`src/evaluate.py`](src/evaluate.py):: `perm_test_auc`, `boot_ci`; [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `r17_tests` | `hasil_revisi/R1_7_tests.json` |
| **R1.8** Full public repository artifacts (manifests, 30-config CV table, predictions, checkpoints) | [`src/train.py`](src/train.py):: `export_revision_artifacts` | `manifests/{cases,labels,exclusions,patients}.csv`, `results/colab_original/{cv_30configs_per_fold,oof_pred,holdout_pred,baselines_pred,matching_sets,fixedk_colab_mean_pred}.csv`, `results/{dense_runpod_oof_pred,uni_oof_pred}.csv`, `checkpoints/{colab_original,runpod_det}/*.pt` |
| **R2.3** Case-selection sensitivity (WT trimming + optional random WT cohort) | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `r23_trimming`; [`revision/egfr_revision_training.py`](revision/egfr_revision_training.py):: `random_wt_cohort` | `hasil_revisi/R2_3_trimming.csv` |
| **R2.4** Reproducible EGFR labels & variant classes from cBioPortal + GDC exclusion audit | [`src/labels.py`](src/labels.py) | `manifests/labels.csv`, `manifests/exclusions.csv`, `manifests/cases.csv`, `manifests/labels_metadata.json` |
| **R2.5** Paired UNI vs DenseNet201 comparison (5 seeds hold-out + identical 5-fold OOF seeds 42–44) | [`revision/egfr_revision_stats.py`](revision/egfr_revision_stats.py):: `r25_backbones`; [`scripts/run_stage.py`](scripts/run_stage.py):: `stage_export_uni` | `hasil_revisi/R2_5_backbone_per_seed.csv`, `hasil_revisi/R2_5_oof_backbone_per_seed.csv`, `hasil_revisi/p10_uni_vs_dense_runpod_oof.json`, `results/uni_oof_pred.csv`, `results/runpod_uni_det/holdout_pred.csv` |
| **R2.6** Controlled high-attention patch removal vs random patch removal (no retraining) | [`src/abmil.py`](src/abmil.py):: `MILNet(mask=...)`; [`revision/egfr_revision_training.py`](revision/egfr_revision_training.py):: `region_removal` | `hasil_revisi/region_removal/summary.csv`, `hasil_revisi/region_removal/per_slide.csv` |

## Completed Revision Results Summary (`NVIDIA RTX PRO 6000 Blackwell`)

All deterministic GPU experiments (`P5`, `P11`, `P3`, `P10`) ran on a single GPU type (**NVIDIA RTX PRO 6000 Blackwell Server Edition**, `Python 3.12.3`, `PyTorch 2.8.0+cu128`, `CUDA 12.8`, `cuDNN 91002`, `scikit-learn 1.10.0`) with deterministic algorithms enabled:

- **Determinism Check (`det_check`, seed 42, 21 epochs):** Hold-out AUROC run1 = `0.7033`, run2 = `0.7033`, `max_weight_diff = 0.0`, `max_pred_diff = 0.0`.
- **P4 / Baselines (`9aaf512` & `c017032`):** OOF `dense_s42 = 0.774` vs `bl_site = 0.579` (`+0.196`, CI `+0.068` to `+0.326`), `bl_count = 0.689`, `bl_both = 0.686`; Hold-out `dense_s42 = 0.713` vs `bl_site = 0.715` (`-0.002`, CI `-0.263` to `+0.270`), `bl_count = 0.677`, `bl_both = 0.647`.
- **P5 Fixed-$K$ ($K = 2{,}000$, seeds 42–44 × 5 runs):**
  - Dev (OOF): `mean_AUROC = 0.709`, `SD_MonteCarlo = 0.020`, `SD_seed = 0.000` (not separable from zero). Full-bag → fixed-$K$ OOF (same deterministic fold models): `0.7815 → 0.7442` (`Spearman = 0.914`).
  - Hold-out: `mean_AUROC = 0.706`, `SD_MonteCarlo = 0.052`, `SD_seed = 0.024`.
- **P11 Controlled Region Removal (`final_model_7e86caa80d12.pt`, 40 hold-out slides, `auc_base = 0.713`):**
  - `0.1%`: median $|\Delta p|$ top = `0.246` vs random = `5.05e-06` (`Wilcoxon p = 1.82e-12`), `12/40` flips vs `0`, `auc_top_removed = 0.737`.
  - `1%`: median $|\Delta p|$ top = `0.429` vs random = `5.24e-05` (`Wilcoxon p = 1.82e-12`), `18/40` flips vs `0`, `auc_top_removed = 0.737`.
  - `5%`: median $|\Delta p|$ top = `0.447` vs random = `3.78e-04` (`Wilcoxon p = 3.64e-12`), `19/40` flips vs `0`, `auc_top_removed = 0.713`.
- **P3 Full Nested CV (31 configs × 5 inner folds × 5 outer folds):**
  - Outer fold AUROCs: `[0.6719, 0.7656, 0.7708, 0.7865, 0.8021]`.
  - Fold-wise Mean ± SD: **`0.7594 ± 0.0510`**; Pooled OOF AUROC: **`0.7258`**; Inner best mean: **`0.8181`**; Optimism (`inner − outer`): **`+0.0587`**; Distinct selected configs: **`5`** (all selected `attention` pooling).
- **P10 UNI vs DenseNet201 OOF (RunPod deterministic, same 160 OOF cases, seeds 42–44):**
  - Per-seed AUROC (UNI vs DenseNet): seed 42 `0.778 vs 0.794` (`p = 0.709`); seed 43 `0.790 vs 0.755` (`p = 0.500`); seed 44 `0.780 vs 0.746` (`p = 0.439`).
  - 3-seed averaged prediction AUROC: UNI **`0.786`** vs DenseNet **`0.781`** (`delta = +0.005`, `95% CI -0.081` to `+0.086`, paired DeLong `p = 0.908`); mean per-seed AUROC: UNI `0.783 ± 0.006` vs DenseNet `0.765 ± 0.026`.

## Additional artifacts for the second-round revision (v1.1.1)

| Manuscript result | File |
|---|---|
| Repeated 5×5 CV, early stopping vs 21 epochs (Section 3.2, Fig. 2) | [`results/colab_original/revisi1/C3_repeated_cv_7e86caa80d12.json`](results/colab_original/revisi1/C3_repeated_cv_7e86caa80d12.json), [`C3_repeated_cv_per_fold_7e86caa80d12.csv`](results/colab_original/revisi1/C3_repeated_cv_per_fold_7e86caa80d12.csv) |
| Patients & validation probabilities per repeated-CV fold (`2,000` rows: `mode, repeat, fold, case_id, val_prob`) | [`results/colab_original/revisi1/C3_repeated_cv_folds.csv`](results/colab_original/revisi1/C3_repeated_cv_folds.csv) |
| Site-preserved CV (Section 3.2, Fig. 2) | [`results/colab_original/revisi1/C1_site_preserved_cv_7e86caa80d12.json`](results/colab_original/revisi1/C1_site_preserved_cv_7e86caa80d12.json), [`C1_site_preserved_cv_7e86caa80d12.csv`](results/colab_original/revisi1/C1_site_preserved_cv_7e86caa80d12.csv) |
| Selection-training times (`fold_time_s`, 30 configs × 5 folds, Section 3.4) | [`results/colab_original/cv_results_7e86caa80d12.json`](results/colab_original/cv_results_7e86caa80d12.json) |
| Final-model, hold-out and preprocessing times (Section 3.4) | [`results/colab_original/timing/efisiensi_komputasi_7e86caa80d12.csv`](results/colab_original/timing/efisiensi_komputasi_7e86caa80d12.csv) |
| Feature-extraction times per WSI (`Tesla T4`, `amp16`, Section 3.4) | [`results/colab_original/timing/timings_extraction_all_amp16.csv`](results/colab_original/timing/timings_extraction_all_amp16.csv) |
| Macenko normalisation times per WSI (sanitized columns, Section 3.4) | [`results/colab_original/timing/macenko_summary.csv`](results/colab_original/timing/macenko_summary.csv) |
| Inference benchmark on a synthetic bag (`K = 57,850`, `A100`) | [`results/colab_original/revisi1/C10_kompleksitas_inferensi_7e86caa80d12.json`](results/colab_original/revisi1/C10_kompleksitas_inferensi_7e86caa80d12.json), [`C10_kompleksitas_inferensi_7e86caa80d12.csv`](results/colab_original/revisi1/C10_kompleksitas_inferensi_7e86caa80d12.csv) |
| Original Colab notebook (sanitized; repeated CV: cell 49; inference benchmark: cell 45) | [`notebooks/00_colab_original_EGFR_DenseNet201_ABMIL.ipynb`](notebooks/00_colab_original_EGFR_DenseNet201_ABMIL.ipynb) |

### Notes
- **Repeated CV cohort.** Repeated CV used `RepeatedStratifiedKFold` over all 200 WSIs (160 development + 40 hold-out cases). It is a secondary analysis: the final model and the hold-out test did not use the repeated-CV models. Every `(mode, repeat)` pair in `C3_repeated_cv_folds.csv` (10/10 pairs: `es`/`fixed` × repeats 1–5) contains **200** unique validation `case_id`s, including all **40/40** hold-out cases.
- **Nested CV: 30 configurations, 31 evaluations.** Each outer fold searched the same 30 configurations as the original selection. The configuration shared by S1 and the tuning grid was trained twice, giving 31 evaluations; both evaluations gave identical AUROCs in every outer fold (`hasil_revisi/nested/nested_history.csv`, verified across folds 0–4). The original search reused the S1 result instead (30 evaluations).
- **Shared stain reference.** A single Macenko reference, built from development slides, was used for all CV, nested-CV and hold-out features. The nested-CV estimate is conditional on this shared preprocessing.
- **Timing & inference measurements.** Macenko normalisation ran on a CPU server, several slides in parallel; `491 s` per WSI (`490.95 s` exact mean in `macenko_summary.csv`, `200/200` status `OK`) is the mean per-slide time (`98,189.5 s` = `27.3 h` summed, wall-clock not recorded). Feature extraction on a `Tesla T4` started after all 200 Macenko archives were complete: `35,318.99 s` (`9.81 h`) GPU encoding (`t_gpu_s`) + `16,716.11 s` (`4.64 h`) archive reads/decoding (`t_wait_s`) + `1,917.87 s` (`0.53 h`) saving `.pt` features (`t_save_s`) = `53,952.97 s` (`14.99 h ≈ 15.0 h`). The 150 selection trainings in `cv_results_7e86caa80d12.json` took `5,189.55 s` (`5,190 s` / `1.44 h ≈ 1.4 h`, mean `34.60 s/fold`) on an `NVIDIA A100-SXM4-80GB`; the final model took `34.36 s` (`34.4 s`). For inference per slide, two distinct measurements are logged: `4.56 ms/slide` (`0.1824 s / 40` actual hold-out WSIs in `checkpoints/colab_original/final_result_7e86caa80d12.json`) and `4.30 ms/slide` (`4.2968 ms` synthetic bag benchmark `K = 57,850` in `C10_kompleksitas_inferensi_7e86caa80d12.json`).
- **Sanitization & excluded files.** In `notebooks/00_colab_original_EGFR_DenseNet201_ABMIL.ipynb` (`73` cells), outputs containing private Google Drive paths (cells `3, 5, 7, 29, 43, 47, 51, 57, 64`) and oversized embedded image output (cell `66`) were cleared while preserving cell `45` (`C10`) and cell `49` (`C3`) with their printed outputs; no tokens or credentials remain. `macenko_summary.csv` retains only `slide, status, patches_in, norm_patch, norm_slide_fallback, dropped, label, split, time_sec`. Large or restricted files (`rev_cache_7e86caa80d12.json`, `.svs` WSIs, patch ZIPs, `.pt` feature bags, and UNI model weights) are intentionally not stored in GitHub.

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
  plots.py                   # Fig3_revised.png & Fig4_revised.png (300 dpi)
revision/
  egfr_revision_stats.py     # CPU statistical audit script (R1.3–R1.7, R2.3, R2.5)
  egfr_revision_training.py  # GPU revision experiments (nested_cv with resume, region_removal, fixed_k)
  hooks.py                   # Adapter connecting egfr_revision_training.py to src/train.Exp
notebooks/
  00_colab_original_EGFR_DenseNet201_ABMIL.ipynb  # Sanitized original Colab notebook (C10: cell 45, C3: cell 49)
  01_pipeline_utama.ipynb    # RunPod runner: env, gerbang Fase 1, ekspor P1/P2/P7, UNI (P10)
  02_revisi_ijies.ipynb      # RunPod runner: P5, statistik, Fig. 3, P11, P3
scripts/
  runpod_setup.sh            # Environment setup, dependencies, and tests on RunPod
  runpod_sync_data.sh        # Sync features/cache from Google Drive to /workspace/data
  runpod_backup_results.sh   # Backup RunPod results to Google Drive
  drive_copy_to_target.sh    # Helper for copying data between Drive folders
  make_zip_index.py          # Generate zip_index.csv for feature-only mode
  check_macenko_reference.py # Optional Macenko reference verification
  run_stage.py               # Stage runner (env, det_check, p5, stats, p11, p3, export_uni)
manifests/                   # cases.csv, labels.csv, exclusions.csv, patients.csv, labels_metadata.json, reference_params.npz
results/
  colab_original/            # Legacy Colab predictions (cv_30configs_per_fold.csv, cv_results_7e86caa80d12.json,
                             #   oof_pred.csv, holdout_pred.csv, holdout_predictions_7e86caa80d12.csv,
                             #   C2_holdout_predictions_7e86caa80d12.csv, C5_oof_predictions_7e86caa80d12.csv,
                             #   baselines_pred.csv, matching_sets.csv, fixedk_colab_mean_pred.csv, patients.csv)
    revisi1/                 # C1_site_preserved_cv_*, C3_repeated_cv_*, C3_repeated_cv_folds.csv, C10_kompleksitas_inferensi_*
    timing/                  # efisiensi_komputasi_7e86caa80d12.csv, timings_extraction_all_amp16.csv, macenko_summary.csv
  dense_runpod_oof_pred.csv  # Deterministic RunPod DenseNet201 OOF predictions (seeds 42–44)
  uni_oof_pred.csv           # Deterministic RunPod UNI OOF predictions (seeds 42–44)
  fixedk_pred.csv            # Fixed-K Monte Carlo × seed predictions (K = 2,000)
  fullbag_oof_seeds.csv      # Matched full-bag OOF predictions (seeds 42–44)
  runpod_retrain_s42/        # Deterministic RunPod DenseNet201 seed-42 verification outputs
  runpod_uni_det/            # Deterministic RunPod UNI 5-seed hold-out predictions
checkpoints/                 # Lightweight ABMIL state_dicts (~1–2 MB each; no WSI/patch/UNI weights)
  colab_original/            # final_model_7e86caa80d12.pt, final_result_7e86caa80d12.json, SIGNATURE_7e86caa80d12.txt
  runpod_det/                # Deterministic ABMIL UNI checkpoints (abmil_uni_s42..46.pt)
hasil_revisi/                # Revision CSV/JSON/PNG outputs (nested/, region_removal/, Fig3_revised.png, Fig4_revised.png)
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

### 2. RunPod (Single-GPU Deterministic Block Execution)

Data yang dibutuhkan hanya fitur `.pt` dan cache hasil lama (±70 GB). ZIP patch tidak disalin: katalog dibaca dari `zip_index.csv` (mode "fitur saja", lihat `scripts/make_zip_index.py`). Eksperimen deterministik (`det_check`, `p5`, `p3`, `export_uni`) dijalankan pada satu tipe GPU yang sama (**NVIDIA RTX PRO 6000 Blackwell Server Edition**):

```bash
bash scripts/runpod_setup.sh                 # clone, pip install, rclone, pytest
rclone config                                # buat remote "gdrive" (login akun Drive)
bash scripts/runpod_sync_data.sh             # Drive -> /workspace/data  (atau --from-source)
python scripts/run_stage.py --stage env
python scripts/run_stage.py --stage det_check
python scripts/run_stage.py --stage p5
python scripts/run_stage.py --stage stats
python scripts/run_stage.py --stage p11
python scripts/run_stage.py --stage p3_smoke
python scripts/run_stage.py --stage p3       # full 31 configs, ~2.5 hrs on RTX PRO 6000
python scripts/run_stage.py --stage export_uni
python scripts/run_stage.py --stage stats
```

Status tiap tahap: `hasil_revisi/stage_status.json`. Notebook `notebooks/01_*.ipynb` dan `02_*.ipynb` memanggil tahap yang sama.

## Releases

- **v1.1.0** (`2026-12-11`, DOI: [`10.5281/zenodo.25075240`](https://doi.org/10.5281/zenodo.25075240)): Complete P1–P11 revision replication package (31-evaluation nested CV, shortcut baselines, fixed-K controls, region removal, paired UNI vs DenseNet201 OOF/hold-out, publication figures, and metadata).
- **v1.1.1** (`2026-12-20`, DOI: [`10.5281/zenodo.25448026`](https://doi.org/10.5281/zenodo.25448026), tag `v1.1.1` at `8b60ef3`): Adds second-round revision verification logs (`C1` site-preserved CV, `C3` repeated 5×5 CV + patient-level `C3_repeated_cv_folds.csv`, `C10` inference benchmark, `cv_results_7e86caa80d12.json`, `efisiensi_komputasi_7e86caa80d12.csv`, `timings_extraction_all_amp16.csv`, sanitized `macenko_summary.csv`, and sanitized `notebooks/00_colab_original_EGFR_DenseNet201_ABMIL.ipynb`).

## Citation

See [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json). Concept DOI (always resolves to the latest Zenodo release): [`10.5281/zenodo.25075239`](https://doi.org/10.5281/zenodo.25075239).

## License

Code is released under the [MIT License](LICENSE). Whole-slide images belong to TCGA-LUAD (GDC Data Portal), and UNI weights are governed by MahmoodLab's CC-BY-NC-ND 4.0 license and are not redistributed here. This software is for research use only.
