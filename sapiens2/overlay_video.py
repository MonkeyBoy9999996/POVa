#!/usr/bin/env python3
"""Sapiens2 pointmap chest-logo overlay (scaffold).

Planned pipeline:
1. Run Sapiens2-0.4B ``Upper_Clothing`` segmentation and dense surface pointmap.
2. Warp ``data/assets/but_logo.png`` over the local chest curvature.
3. Reuse the shared illumination-aware compositing in ``core/compositing.py``.

This scaffold matches the ``pkh/overlay_video.py`` CLI but does not render yet.
Model checkpoints will be resolved from ``models/`` through
``core.paths.model_path`` when the implementation is added.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.paths import DEFAULT_LOGO


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video", type=Path, help="Input video file")
    parser.add_argument("--output", type=Path, help="Optional MP4 output")
    args = parser.parse_args()

    args.video = args.video.expanduser().resolve()
    if not args.video.is_file():
        parser.error(f"Video does not exist: {args.video}")
    if args.output:
        args.output = args.output.expanduser().resolve()
        if args.output == args.video:
            parser.error("Output must differ from the input video")
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}")
    if not DEFAULT_LOGO.is_file():
        parser.error(f"Logo does not exist: {DEFAULT_LOGO}")
    return args


def main() -> int:
    args = parse_args()
    print(
        f"Input: {args.video}\nLogo: {DEFAULT_LOGO}\n"
        "Sapiens2 pointmap overlay is not implemented yet.",
        flush=True,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
