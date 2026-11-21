#!/usr/bin/env bash
# Install the DensePose video runtime and official R50-FPN checkpoint.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ $# -gt 0 ]]; then
    echo "install_densepose.sh takes no arguments" >&2
    exit 2
fi
PY=.venv/bin/python
[[ -x "$PY" ]] || python3 -m venv .venv
"$PY" -m pip install -r requirements.txt

SOURCE=third_party/detectron2
REVISION=247691a1c292654867deb35cabb27f18d75a1363
if [[ ! -d "$SOURCE/.git" ]]; then
    git clone --no-checkout --filter=blob:none https://github.com/facebookresearch/detectron2.git "$SOURCE"
    git -C "$SOURCE" fetch --depth 1 origin "$REVISION"
    git -C "$SOURCE" checkout --detach "$REVISION"
fi
if [[ "$(git -C "$SOURCE" rev-parse HEAD)" != "$REVISION" ]]; then
    echo "$SOURCE must use revision $REVISION" >&2
    exit 1
fi
"$PY" - <<'PY'
from pathlib import Path

# Keep the pinned source compatible with newer PyTorch APIs.
edits = {
    "modeling/anchor_generator.py": (
        "torch.meshgrid(shifts_y, shifts_x)",
        'torch.meshgrid(shifts_y, shifts_x, indexing="ij")',
    ),
    "utils/tracing.py": (
        "from torch.fx._symbolic_trace import is_fx_tracing as is_fx_tracing_current",
        "from torch.fx import _symbolic_trace\n"
        "    is_fx_tracing_current = getattr(_symbolic_trace, "
        '"is_fx_symbolic_tracing", _symbolic_trace.is_fx_tracing)',
    ),
}
for name, (old, new) in edits.items():
    path = Path("third_party/detectron2/detectron2") / name
    source = path.read_text()
    if old not in source and new not in source:
        raise RuntimeError(f"Unexpected Detectron2 source: {path}")
    path.write_text(source.replace(old, new))
PY
MAX_JOBS="${MAX_JOBS:-1}" "$PY" -m pip install --no-build-isolation "./$SOURCE"

"$PY" - <<'PY'
from pathlib import Path
from torch.hub import download_url_to_file
from archive.densepose_overlay.inference import CHECKPOINT, MODEL_URL

CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
if not CHECKPOINT.is_file():
    temporary = Path(str(CHECKPOINT) + ".part")
    download_url_to_file(MODEL_URL, temporary)
    temporary.replace(CHECKPOINT)
PY

echo "Run: .venv/bin/python archive/densepose_overlay/overlay_video.py INPUT.mp4 OUTPUT.mp4"
