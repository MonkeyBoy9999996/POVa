#!/usr/bin/env bash
#
# Render every benchmark clip with every active method, then build the
# randomized A/B/C comparison grids.
#
# Usage:
#   ./scripts/render_videos.sh
#
# Activate the project environment first (`source .venv/bin/activate`). The
# sapiens2 and sam3d pipelines require CUDA.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# pkh opens a preview window. On Wayland, force the X11 Qt plugin because the
# OpenCV build only ships xcb.
if [[ -n "${WAYLAND_DISPLAY:-}" ]]; then
    export QT_QPA_PLATFORM=xcb
fi

python pkh/overlay_video.py data/input_videos/bellingham.mp4 outputs/bellingham_pkh.mp4
python sapiens2/overlay_video.py data/input_videos/bellingham.mp4 outputs/bellingham_sapiens2.mp4
python sam3d/overlay_video.py data/input_videos/bellingham.mp4 outputs/bellingham_sam3d.mp4

python pkh/overlay_video.py data/input_videos/bellingham_vazquez.mp4 outputs/bellingham_vazquez_pkh.mp4
python sapiens2/overlay_video.py data/input_videos/bellingham_vazquez.mp4 outputs/bellingham_vazquez_sapiens2.mp4
python sam3d/overlay_video.py data/input_videos/bellingham_vazquez.mp4 outputs/bellingham_vazquez_sam3d.mp4

python pkh/overlay_video.py data/input_videos/lewandowski.mp4 outputs/lewandowski_pkh.mp4
python sapiens2/overlay_video.py data/input_videos/lewandowski.mp4 outputs/lewandowski_sapiens2.mp4
python sam3d/overlay_video.py data/input_videos/lewandowski.mp4 outputs/lewandowski_sam3d.mp4

python pkh/overlay_video.py data/input_videos/ronaldo.mp4 outputs/ronaldo_pkh.mp4
python sapiens2/overlay_video.py data/input_videos/ronaldo.mp4 outputs/ronaldo_sapiens2.mp4
python sam3d/overlay_video.py data/input_videos/ronaldo.mp4 outputs/ronaldo_sam3d.mp4

python pkh/overlay_video.py data/input_videos/salah.mp4 outputs/salah_pkh.mp4
python sapiens2/overlay_video.py data/input_videos/salah.mp4 outputs/salah_sapiens2.mp4
python sam3d/overlay_video.py data/input_videos/salah.mp4 outputs/salah_sam3d.mp4

python scripts/make_comparison_grids.py
