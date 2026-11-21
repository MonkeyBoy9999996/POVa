#!/usr/bin/env python3
"""Paint the chest logo with DensePose: INPUT.mp4 OUTPUT.mp4."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch

from core.compositing import load_logo
from core.paths import DEFAULT_LOGO
from core.log import log
from archive.densepose_overlay.chest import render
from archive.densepose_overlay.inference import CHECKPOINT, CONFIG, load_model, predict


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input video file")
    parser.add_argument("output", type=Path, help="Output MP4 video file")
    args = parser.parse_args()
    args.input = args.input.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not args.input.is_file():
        parser.error(f"Input video does not exist: {args.input}")
    if args.input == args.output:
        parser.error("Output must differ from the input video")
    return args


def main():
    args = parse_args()
    missing = [str(path) for path in (DEFAULT_LOGO, CONFIG, CHECKPOINT) if not path.is_file()]
    if missing:
        log("Missing " + ", ".join(missing) + "; run ./archive/install_densepose.sh")
        return 1
    if not torch.cuda.is_available():
        log("DensePose video overlay requires CUDA.")
        return 1

    cap = cv2.VideoCapture(str(args.input))
    writer = None
    count = 0
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {args.input}")
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Video contains no readable frames")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
            log("Input FPS unavailable; output will use 30 FPS.")
        height, width = frame.shape[:2]
        logo = load_logo()
        model = load_model()
        log(f"Input: {args.input}")
        log(f"Source: {width}x{height}, {fps:.2f} FPS | DensePose R50-FPN")
        log("Processing every frame. Ctrl+C to stop.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create output video: {args.output}")
        while True:
            people = predict(model, frame)
            overlaid, painted = render(frame, people, logo)
            writer.write(overlaid)
            count += 1
            if count % 30 == 0:
                log(f"Frame {count} | painted {painted}/{len(people)}")
            ok, frame = cap.read()
            if not ok:
                break
    except KeyboardInterrupt:
        log("Stopped.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        log(f"Processed {count} frames.")
        if count:
            log(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
