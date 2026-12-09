#!/usr/bin/env bash
# Unduh bahan komputasi dari Google Drive ke network volume RunPod (/workspace/data).
#   bash scripts/runpod_sync_data.sh                # dari Drive Atta (<target>/komputasi), setelah drive_copy_to_target.sh
#   bash scripts/runpod_sync_data.sh --from-source  # langsung dari folder Natasya/Alven (tanpa kuota Drive Atta)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
R="${RCLONE_REMOTE:-gdrive}"
DATA=/workspace/data
FLAGS=(--transfers 8 --checkers 16 --drive-acknowledge-abuse -P)
mkdir -p "$DATA"
if [ "${1:-}" = "--from-source" ]; then
  WORK="${R},root_folder_id=${SOURCE_WORK_FOLDER_ID:-1GCs4Temrh8msLWRrR-2YODpAjYisohRs}:"
  WSI="${R},root_folder_id=${SOURCE_WSI_FOLDER_ID:-1K1oUrG5TlJ6WztFemMn3QBLe3kF5myw3}:"
  WSI_PATCH="${WSI}Patches_Macenko"
else
  WORK="${R},root_folder_id=${TARGET_FOLDER_ID:-1YGOywI85uTpXiCsytcNE_VDKjXrLwku-}:komputasi/EGFR_DenseNet201_ABMIL_py"
  WSI="${R},root_folder_id=${TARGET_FOLDER_ID:-1YGOywI85uTpXiCsytcNE_VDKjXrLwku-}:komputasi/TCGA-LUAD-WSI"
  WSI_PATCH="${WSI}/Patches_Macenko"
fi
# Folder kerja: fitur + cache. Lewati notebook/ipynb besar & gambar.
rclone copy "$WORK" "$DATA/EGFR_DenseNet201_ABMIL_py" "${FLAGS[@]}" --exclude "*.ipynb" --exclude "*.png"
rclone copy "$WSI" "$DATA/TCGA-LUAD-WSI" "${FLAGS[@]}" \
  --include "/Patches_Macenko/macenko_summary.csv" --include "/Patches_Macenko/zip_index.csv" \
  --include "/Patches_Macenko/reference/**" --include "/*.csv" --include "/*.py"
if [ ! -f "$DATA/TCGA-LUAD-WSI/Patches_Macenko/zip_index.csv" ]; then
  rclone lsf -R --files-only --include "*.zip" "$WSI_PATCH" > /tmp/zips.txt
  python scripts/make_zip_index.py --from-list /tmp/zips.txt --out "$DATA/TCGA-LUAD-WSI/Patches_Macenko/zip_index.csv"
fi
echo "Cek:"
ls "$DATA/EGFR_DenseNet201_ABMIL_py/features_all_amp16" | wc -l        # harus 200
ls "$DATA/EGFR_DenseNet201_ABMIL_py/features_all_uni_amp16" | wc -l    # harus 200
ls -lh "$DATA/TCGA-LUAD-WSI/Patches_Macenko/zip_index.csv" "$DATA/TCGA-LUAD-WSI/Patches_Macenko/macenko_summary.csv"
du -sh "$DATA"/*
