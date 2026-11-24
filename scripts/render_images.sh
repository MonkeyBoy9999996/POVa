#!/usr/bin/env bash
#
# Render every image in data/soccernet_closeups_998 with every active method.
#
# Usage:
#   ./scripts/render_images.sh
#
# Activate the project environment first (`source .venv/bin/activate`). The
# sapiens2 and sam3d pipelines require CUDA.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

python scripts/render_dataset_images.py --method pkh
python scripts/render_dataset_images.py --method sapiens2
python scripts/render_dataset_images.py --method sam3d
