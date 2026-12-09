#!/usr/bin/env bash
# Sekali per pod baru (template PyTorch 2.x + CUDA). Network volume di-mount di /workspace.
set -euo pipefail
cd /workspace
[ -d egfr-luad-densenet201-abmil-shortcut-audit ] || git clone https://github.com/attaramadhani/egfr-luad-densenet201-abmil-shortcut-audit.git
cd egfr-luad-densenet201-abmil-shortcut-audit
pip install -q -r requirements.txt
command -v rclone >/dev/null || (curl -fsSL https://rclone.org/install.sh | bash)
python -m pytest -q tests          # semua test (termasuk test MILNet yang butuh torch) harus lulus
nvidia-smi --query-gpu=name,memory.total --format=csv
free -g | head -2
df -h /workspace | tail -1
echo "Berikutnya: rclone config (remote 'gdrive'), lalu bash scripts/runpod_sync_data.sh"
