#!/usr/bin/env bash
#
# Install SAM 3D Body for inference (used by notebooks/sam3d_chest_demo.ipynb).
#
#   ./install_sam3d.sh
#
# Always a fresh install: existing third_party/sam-3d-body and
# models/sam-3d-body-dinov3 are deleted first, then the repo is cloned and the
# ~2.9 GB of checkpoints are downloaded again. Python packages come from
# requirements.txt into the project .venv (created if missing).
#
# Optional: export HF_TOKEN=... to use the official gated repo and to lift
# Hugging Face rate limits. Without it the public copy of the same commit is used.
#
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ $# -gt 0 ]]; then
    echo "install_sam3d.sh takes no arguments" >&2
    exit 2
fi

PY=.venv/bin/python
[[ -x "$PY" ]] || python3 -m venv .venv

echo "==> python packages"
"$PY" -m pip install -r requirements.txt

echo "==> sam-3d-body (the repo has no setup.py, it is imported from third_party)"
rm -rf third_party/sam-3d-body
git clone --depth 1 https://github.com/facebookresearch/sam-3d-body third_party/sam-3d-body

echo "==> checkpoints (~2.9 GB)"
rm -rf models/sam-3d-body-dinov3
# facebook/sam-3d-body-dinov3 is gated: its files need an accepted access request
# on Hugging Face, otherwise the download returns 401. jetjodh/sam-3d-body-dinov3
# is a public copy of the same commit, so the install works without asking.
"$PY" - <<'PY'
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

target = dict(local_dir="models/sam-3d-body-dinov3", allow_patterns=["*.ckpt", "*.pt", "*.yaml"])
try:
    snapshot_download(repo_id="facebook/sam-3d-body-dinov3", **target)
    print("    downloaded from facebook/sam-3d-body-dinov3")
except HfHubHTTPError:
    snapshot_download(
        repo_id="jetjodh/sam-3d-body-dinov3",
        revision="1f026b2cc9076fd460243dae553cff9b0dcd199d",
        **target,
    )
    print("    downloaded from jetjodh/sam-3d-body-dinov3 (public copy, same commit)")
PY

echo "==> done"
echo "run the demo with: python -m nbconvert --to notebook --execute --inplace notebooks/sam3d_chest_demo.ipynb"
