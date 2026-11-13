#!/usr/bin/env python3
"""Render a chest logo onto every frame of a video.

Run with the project's Python environment:

    python pkh/overlay_video.py data/input_videos/ronaldo.mp4

The VUT ``T`` symbol from ``data/assets/but_logo.png`` is projected onto the
chest of the segmented player using the torso quad.  Takes a single argument:
the video file to play.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch

from core.paths import DEFAULT_LOGO
from core.segmentation import (
    SegmentationOptions,
    init_sam as load_sam,
    init_yolo as load_yolo,
    process_image,
)
from pkh.overlay import load_logo, overlay_logo

# -------------------------- Editable settings --------------------------
YOLO_MODEL = "yolo26n-pose.pt"
SAM_MODEL = "sam2.1_t.pt"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
YOLO_IMGSZ = 320
SAM_IMGSZ = 640
KEYPOINT_CONFIDENCE = 0.5
MIN_MASK_AREA = 3000

# -----------------------------------------------------------------------


def init_models():
    pose_model = load_yolo(YOLO_MODEL, device=DEVICE)
    sam = load_sam(SAM_MODEL, device=DEVICE, imgsz=SAM_IMGSZ)
    return pose_model, sam


def process_frame(frame, pose_model, sam, options):
    return process_image(
        frame,
        pose_model,
        sam,
        device=DEVICE,
        yolo_imgsz=YOLO_IMGSZ,
        options=options,
    )


def render(frame, jerseys, logo):
    """Return the composited frame and the number of players that were painted."""
    canvas = frame.copy()
    painted = 0
    for jersey in jerseys:
        if int(np.count_nonzero(jersey.mask)) < MIN_MASK_AREA:
            continue
        if overlay_logo(
            canvas,
            jersey.mask,
            jersey.torso_points,
            logo,
            frame,
        ):
            painted += 1
    return canvas, painted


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
    return args


def main() -> int:
    args = parse_args()
    logo = load_logo(DEFAULT_LOGO)
    options = SegmentationOptions(
        keypoint_confidence=KEYPOINT_CONFIDENCE,
        use_person_mask=True,
        subtract_shorts=True,
    )

    cap = cv2.VideoCapture(str(args.video))
    writer = None
    count = 0
    can_display = True
    try:
        cv2.namedWindow("logo overlay | Q / Esc to quit", cv2.WINDOW_NORMAL)
    except cv2.error:
        can_display = False
        print("No GUI backend available; running headless.", flush=True)

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {args.video}")
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Video contains no readable frames")
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(source_fps) or source_fps <= 0:
            source_fps = 30.0
            print("Input FPS unavailable; output will use 30 FPS.", flush=True)

        print(
            f"Input: {args.video}\nDevice: {DEVICE}\n"
            f"YOLO: {YOLO_MODEL} | SAM2: {SAM_MODEL}\n"
            f"YOLO imgsz: {YOLO_IMGSZ} | SAM2 imgsz: {SAM_IMGSZ} | "
            f"Logo: {DEFAULT_LOGO}\n"
            f"Source: {frame.shape[1]}x{frame.shape[0]}, {source_fps:.2f} FPS",
            flush=True,
        )

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(
                str(args.output),
                cv2.VideoWriter_fourcc(*"mp4v"),
                source_fps,
                (frame.shape[1], frame.shape[0]),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Cannot create output video: {args.output}")

        pose_model, sam = init_models()
        print("Processing every frame at maximum speed. Ctrl+C / Q / Esc to stop.", flush=True)

        while True:
            result = process_frame(frame, pose_model, sam, options)
            overlaid, painted = render(frame, result.jerseys, logo)
            count += 1
            if writer is not None:
                writer.write(overlaid)

            if can_display:
                cv2.imshow("logo overlay | Q / Esc to quit", overlaid)
                stop = (cv2.waitKey(1) & 0xFF) in (27, ord("q")) or (
                    cv2.getWindowProperty("logo overlay | Q / Esc to quit", cv2.WND_PROP_VISIBLE) < 1
                )
            else:
                stop = False
            if stop:
                break
            ok, frame = cap.read()
            if not ok:
                break

            if count % 30 == 0:
                print(f"Frame {count} | painted {painted}/{len(result.jerseys)}", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if can_display:
            cv2.destroyAllWindows()
        print(f"Processed {count} frames.", flush=True)
        if args.output:
            print(f"Saved: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())