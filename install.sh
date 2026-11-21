#!/usr/bin/env bash
#
# One-time setup for the three active chest-logo pipelines: pkh, sapiens2 and
# sam3d.
#
#   ./install.sh                 install, then print the activation command
#   source install.sh            install and activate .venv in this shell
#   source .venv/bin/activate    activate after ./install.sh
#
# The installer creates .venv (Python >= 3.12), installs requirements.txt,
# clones the pinned SAM 3D Body source into third_party/, and downloads the
# missing model weights into models/.  Existing pieces are reused, so rerunning
# it is safe.  Datasets and the benchmark clips are NOT downloaded here; run the
# scripts in scripts/ manually (see README.md).  DensePose is archived and has
# its own installer.
#
# Sourcing is guarded: the install body runs in a subshell with `set -e`, never
# changes the caller's working directory and never calls `exit` on the sourced
# path.  A failure returns non-zero without closing your interactive shell.
#
# Optional: export HF_TOKEN=... before running to use the official gated SAM 3D
# Body repository and to lift Hugging Face rate limits.  Without it the installer
# falls back to the public copy of the same commit.

SOURCED=0
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    SOURCED=1
fi

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

SAM3D_SRC="third_party/sam-3d-body"
SAM3D_COMMIT="b5c765a0d89d789985e186d396315e7590887b94"
SAM3D_WEIGHTS="models/sam-3d-body-dinov3"

usage() {
    cat <<'EOF'
Usage:
  ./install.sh          Install into .venv and print the activation command.
  source install.sh     Install and activate .venv in the current shell.
  ./install.sh --help   Show this message.

The installer prepares pkh, sapiens2 and sam3d. It does not download datasets;
run the scripts in scripts/ manually after activation.
EOF
}

activate_venv() {
    local restore_nounset=0 status
    if [[ $- == *u* ]]; then
        restore_nounset=1
        set +u
    fi
    # shellcheck disable=SC1091
    source "$ROOT/.venv/bin/activate"
    status=$?
    if (( restore_nounset )); then
        set -u
    fi
    return "$status"
}

run_install() {
    set -euo pipefail
    trap 'status=$?; printf "install.sh: stopped at line %s (exit %s)\n" "$LINENO" "$status" >&2' ERR
    cd "$ROOT"

    command -v git >/dev/null 2>&1 || {
        echo "install.sh: git is required." >&2
        return 1
    }

    if [[ -x .venv/bin/python ]]; then
        PY=.venv/bin/python
    else
        command -v python3 >/dev/null 2>&1 || {
            echo "install.sh: python3 is required." >&2
            return 1
        }
        python3 - <<'PY' || {
import sys
raise SystemExit(0 if sys.version_info >= (3, 12) else 1)
PY
            echo "install.sh: Python >= 3.12 is required." >&2
            return 1
        }
        echo "==> creating .venv"
        python3 -m venv .venv
        PY=.venv/bin/python
    fi

    "$PY" - <<'PY'
import sys
if sys.version_info < (3, 12):
    raise SystemExit(
        f"install.sh: .venv uses Python {sys.version.split()[0]}; >= 3.12 is required. "
        "Remove .venv and rerun."
    )
PY

    echo "==> installing Python packages"
    "$PY" -m pip install --upgrade pip
    "$PY" -m pip install -r requirements.txt

    echo "==> preparing third_party/sam-3d-body"
    mkdir -p third_party
    if [[ -d "$SAM3D_SRC/.git" ]]; then
        current="$(git -C "$SAM3D_SRC" rev-parse HEAD 2>/dev/null || true)"
        if [[ "$current" != "$SAM3D_COMMIT" ]]; then
            git -C "$SAM3D_SRC" fetch --depth 1 origin "$SAM3D_COMMIT"
            git -C "$SAM3D_SRC" checkout --detach "$SAM3D_COMMIT"
        fi
    elif [[ -e "$SAM3D_SRC" ]]; then
        echo "install.sh: $SAM3D_SRC exists but is not a git checkout; remove it and rerun." >&2
        return 1
    else
        git clone --no-checkout --filter=blob:none \
            https://github.com/facebookresearch/sam-3d-body "$SAM3D_SRC"
        git -C "$SAM3D_SRC" fetch --depth 1 origin "$SAM3D_COMMIT"
        git -C "$SAM3D_SRC" checkout --detach "$SAM3D_COMMIT"
    fi

    echo "==> preparing pkh weights"
    mkdir -p models
    "$PY" - <<'PY'
from pathlib import Path

from ultralytics import SAM, YOLO

from core.paths import model_path

for model_class, name in ((YOLO, "yolo26n-pose.pt"), (SAM, "sam2.1_t.pt")):
    path = Path(model_path(name))
    if path.is_file() and path.stat().st_size == 0:
        path.unlink()
    if not path.is_file():
        print(f"    downloading {name}")
        model_class(str(path))
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"install.sh: missing {path} after download")
PY

    echo "==> preparing sapiens2 checkpoints"
    "$PY" - <<'PY'
from pathlib import Path

from huggingface_hub import snapshot_download

from sapiens2.inference import CHECKPOINTS, MODEL_SPECS

names = ("config.json", "preprocessor_config.json", "model.safetensors")
for repo_id, revision, directory in MODEL_SPECS.values():
    directory = Path(directory)
    if all((directory / name).is_file() and (directory / name).stat().st_size > 0 for name in names):
        print(f"    already present: {directory}")
        continue
    snapshot_download(
        repo_id=repo_id,
        revision=revision,
        local_dir=str(directory),
        allow_patterns=list(names),
    )

missing = [str(path) for path in CHECKPOINTS if not path.is_file() or path.stat().st_size == 0]
if missing:
    raise SystemExit("install.sh: missing sapiens2 checkpoints: " + ", ".join(missing))
PY

    echo "==> preparing sam3d checkpoints"
    "$PY" - <<'PY'
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

target = Path("models/sam-3d-body-dinov3")
required = (
    target / "model.ckpt",
    target / "assets/mhr_model.pt",
    target / "model_config.yaml",
)
patterns = ["*.ckpt", "*.pt", "*.yaml"]

if not all(path.is_file() and path.stat().st_size > 0 for path in required):
    target.mkdir(parents=True, exist_ok=True)
    try:
        snapshot_download(
            repo_id="facebook/sam-3d-body-dinov3",
            local_dir=str(target),
            allow_patterns=patterns,
        )
        print("    downloaded from facebook/sam-3d-body-dinov3")
    except HfHubHTTPError:
        snapshot_download(
            repo_id="jetjodh/sam-3d-body-dinov3",
            revision="1f026b2cc9076fd460243dae553cff9b0dcd199d",
            local_dir=str(target),
            allow_patterns=patterns,
        )
        print("    downloaded from jetjodh/sam-3d-body-dinov3 (public copy, same commit)")

missing = [str(path) for path in required if not path.is_file() or path.stat().st_size == 0]
if missing:
    raise SystemExit("install.sh: missing sam3d checkpoints: " + ", ".join(missing))
PY

    echo "==> checking imports"
    "$PY" - <<'PY'
import importlib

for name in (
    "torch", "torchvision", "cv2", "ultralytics", "transformers",
    "safetensors", "huggingface_hub",
):
    module = importlib.import_module(name)
    print(f"    {name:16s} {getattr(module, '__version__', '?')}")

import torch
print(f"    CUDA available: {torch.cuda.is_available()}")
PY

    cat <<EOF

Setup complete.
  interpreter : $ROOT/.venv/bin/python
  pkh         : models/yolo26n-pose.pt, models/sam2.1_t.pt
  sapiens2    : models/sapiens2/{seg,pointmap}-0.4b
  sam3d       : third_party/sam-3d-body + $SAM3D_WEIGHTS

Datasets are not downloaded. After activation, fetch the benchmark clips and
the VUT logo (data/assets/but_logo.png), and optionally the segmentation set:

  python scripts/download_benchmark_videos.py
  python scripts/download_dataset.py
EOF
}

main() {
    if (( SOURCED )); then
        if ! ( run_install ); then
            echo "install.sh: setup failed; .venv was not activated." >&2
            return 1
        fi
        if activate_venv; then
            echo
            echo "Activated $ROOT/.venv in this shell. Run 'deactivate' to leave it."
            return 0
        fi
        echo "install.sh: setup succeeded but activation failed; run:" >&2
        echo "  source $ROOT/.venv/bin/activate" >&2
        return 1
    fi

    if ! ( run_install ); then
        echo "install.sh: setup failed." >&2
        exit 1
    fi

    cat <<EOF

Activate the environment in this shell:

  source $ROOT/.venv/bin/activate

Or run both steps at once next time with:

  source install.sh
EOF
    return 0
}

case "${1:-}" in
    -h|--help)
        usage
        if (( SOURCED )); then
            return 0
        fi
        exit 0
        ;;
esac

if (( ! SOURCED )) && (( $# > 0 )); then
    echo "install.sh takes no arguments (use --help for usage)." >&2
    exit 2
fi

main
