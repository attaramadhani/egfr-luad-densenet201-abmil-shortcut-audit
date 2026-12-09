#!/usr/bin/env bash
# Salin (server-side, TANPA mengunduh) semua bahan komputasi dari folder sumber (Natasya/Alven)
# ke Google Drive milik Atta:  <target>/komputasi/...
# Bisa dijalankan dari laptop (Windows: Git Bash / WSL) atau dari pod RunPod. Butuh rclone >= 1.64
# dan remote "gdrive" (rclone config, login dengan akun pemilik folder target).
#
# PENTING: salinan ±70 GB memakai KUOTA Drive akun tujuan. Akun gratis (15 GB) TIDAK cukup.
# Kalau kuota kurang, lewati skrip ini dan pakai runpod_sync_data.sh --from-source (langsung dari sumber).
set -euo pipefail
R="${RCLONE_REMOTE:-gdrive}"
TARGET_ID="${TARGET_FOLDER_ID:-1YGOywI85uTpXiCsytcNE_VDKjXrLwku-}"      # Riset_2_EGFR_DenseNet201_IJIES (Atta)
WORK_ID="${SOURCE_WORK_FOLDER_ID:-1GCs4Temrh8msLWRrR-2YODpAjYisohRs}"   # EGFR_DenseNet201_ABMIL_py (Natasya)
WSI_ID="${SOURCE_WSI_FOLDER_ID:-1K1oUrG5TlJ6WztFemMn3QBLe3kF5myw3}"     # TCGA-LUAD-WSI
SRC_WORK="${R},root_folder_id=${WORK_ID}:"
SRC_WSI="${R},root_folder_id=${WSI_ID}:"
DST="${R},root_folder_id=${TARGET_ID}:komputasi"
FLAGS=(--server-side-across-configs --transfers 8 --checkers 16 --drive-acknowledge-abuse -P)

echo "== 1/3 Folder kerja (fitur DenseNet & UNI, splits, inventaris, cache CV, hasil 03-06) =="
rclone copy "$SRC_WORK" "$DST/EGFR_DenseNet201_ABMIL_py" "${FLAGS[@]}"

echo "== 2/3 Metadata TCGA-LUAD-WSI (TANPA zip patch & WSI) =="
rclone copy "$SRC_WSI" "$DST/TCGA-LUAD-WSI" "${FLAGS[@]}" \
  --include "/Patches_Macenko/macenko_summary.csv" \
  --include "/Patches_Macenko/reference/**" \
  --include "/Tissue_Detection/*.csv" \
  --include "/*.csv" --include "/*.py" --include "/*.xlsx"

echo "== 3/3 Daftar nama zip patch (untuk mode fitur saja) =="
rclone lsf -R --files-only --include "*.zip" "${SRC_WSI}Patches_Macenko" > /tmp/zips.txt
python scripts/make_zip_index.py --from-list /tmp/zips.txt --out /tmp/zip_index.csv
rclone copyto /tmp/zip_index.csv "$DST/TCGA-LUAD-WSI/Patches_Macenko/zip_index.csv"

echo "Cek ukuran & jumlah file:"
rclone size "$SRC_WORK"
rclone size "$DST/EGFR_DenseNet201_ABMIL_py"
