#!/usr/bin/env bash
# Install the video runtime and pinned Sapiens2-0.4B checkpoints.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ $# -gt 0 ]]; then
    echo "install_sapiens2.sh takes no arguments" >&2
    exit 2
fi
PY=.venv/bin/python
if [[ ! -x "$PY" ]]; then
    python3 -c 'import sys; assert sys.version_info >= (3, 12), "Python >=3.12 required"'
    python3 -m venv .venv
fi
"$PY" -c 'import sys; assert sys.version_info >= (3, 12), "Python >=3.12 required"'
"$PY" -m pip install -r requirements.txt

"$PY" - <<'PY'
from huggingface_hub import snapshot_download
from sam3d.detect import load_yolo
from sapiens2.inference import MODEL_SPECS

load_yolo()
for repo, revision, directory in MODEL_SPECS.values():
    snapshot_download(
        repo_id=repo, revision=revision, local_dir=directory,
        allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"],
    )
PY

echo "Run: .venv/bin/python sapiens2/overlay_video.py INPUT.mp4 OUTPUT.mp4"
