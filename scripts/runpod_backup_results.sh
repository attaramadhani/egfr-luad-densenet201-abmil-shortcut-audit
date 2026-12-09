#!/usr/bin/env bash
# Cadangkan hasil ke Drive Atta (<target>/hasil_runpod/<tanggal>) sebelum pod dihapus.
set -euo pipefail
R="${RCLONE_REMOTE:-gdrive}"
DST="${R},root_folder_id=${TARGET_FOLDER_ID:-1YGOywI85uTpXiCsytcNE_VDKjXrLwku-}:hasil_runpod/$(date +%Y%m%d_%H%M)"
for d in hasil_revisi results checkpoints manifests data; do
  [ -d "$d" ] && rclone copy "$d" "$DST/$d" -P
done
echo "Tersimpan di Drive: hasil_runpod/"
