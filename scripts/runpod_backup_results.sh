#!/usr/bin/env bash
# Cadangkan hasil ke Drive Atta (<target>/hasil_runpod/<tanggal>) sebelum pod dihapus.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
R="${RCLONE_REMOTE:-gdrive}"
STAMP="$(date +%Y%m%d_%H%M)"
DST="${R},root_folder_id=${TARGET_FOLDER_ID:-1YGOywI85uTpXiCsytcNE_VDKjXrLwku-}:hasil_runpod/${STAMP}"
FLAGS=(--transfers 8 --checkers 16 -P)
for d in hasil_revisi results checkpoints manifests data; do
  [ -d "$d" ] && rclone copy "$d" "$DST/$d" "${FLAGS[@]}"
done
MODEL_STORE="${MODEL_STORE:-/workspace/data/model_fold}"
[ -d "$MODEL_STORE" ] && rclone copy "$MODEL_STORE" "$DST/model_fold" "${FLAGS[@]}"
rclone lsd "$DST"
echo "Tersimpan di Drive: hasil_runpod/${STAMP}/"
