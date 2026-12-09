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
  01_pipeline_utama.ipynb    # Colab runner for Fase 1 reproduction & P1/P2 artifact export
  02_revisi_ijies.ipynb      # Colab A100 runner for P3, P4, P5, P6, P8, P10, P11
manifests/                   # cases.csv, labels.csv, exclusions.csv, patients.csv, labels_metadata.json
results/                     # Exported prediction CSVs, 30-config CV table, baselines, matching sets
checkpoints/                 # Lightweight ABMIL state_dicts (~2 MB each; no WSI/patch/UNI weights)
hasil_revisi/                # Revision CSV/JSON/PNG outputs
tests/                       # Unit tests (ABMIL equivalence, P7 perm/boot, P4/P5, P8 plots, P3/P11)
```

## How to Run

### 1. Local CPU Verification & Label Manifests
```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python src/labels.py --cohort_csv manifests/patients.csv --out_dir manifests
```

### 2. Google Colab A100 (Feature Bags & GPU Revision Experiments)
1. Mount Google Drive containing `EGFR_DenseNet201_ABMIL_py` and `TCGA-LUAD-WSI`.
2. Open [`notebooks/01_pipeline_utama.ipynb`](notebooks/01_pipeline_utama.ipynb) to verify the Fase 1 reproduction gate (`0.713` hold-out AUROC, `0.774` OOF pooled AUROC, `525,058` parameters) and export P1 artifacts (`results/`, `checkpoints/`, `hasil_revisi/software_versions.json`).
3. Open [`notebooks/02_revisi_ijies.ipynb`](notebooks/02_revisi_ijies.ipynb) to run P5 fixed-$K$ inference, `revision/egfr_revision_stats.py`, P8 `Fig3_revised.png`, P11 `region_removal`, P3 `nested_cv` (supports multi-session resume via `fold_<k>.json`), and P10 `uni_oof_pred.csv`.

## Citation

See [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

## License

Code is released under the [MIT License](LICENSE). Whole-slide images belong to TCGA-LUAD (GDC Data Portal), and UNI weights are governed by MahmoodLab's CC-BY-NC-ND 4.0 license and are not redistributed here. This software is for research use only.
