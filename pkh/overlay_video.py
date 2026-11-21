#!/usr/bin/env python3
"""Render a chest logo onto every frame of a video.

Run with the project's Python environment:

    python pkh/overlay_video.py data/input_videos/ronaldo.mp4 outputs/ronaldo_pkh.mp4

The VUT ``T`` symbol from ``data/assets/but_logo.png`` is projected onto the
chest of the segmented player using the torso quad.  Front-facing players get
the red logo; back-facing players get an in-memory FIT-blue variant.  Takes two
positional arguments: the input video file and the output video file to write.
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch

from core.compositing import fit_blue_logo
from core.paths import DEFAULT_LOGO
from core.pose import facing_2d
from core.segmentation import (
    SegmentationOptions,
    init_sam as load_sam,
    init_yolo as load_yolo,
    process_image,
)
from pkh.overlay import load_logo, overlay_logo

YOLO_MODEL = "yolo26n-pose.pt"
SAM_MODEL = "sam2.1_t.pt"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
YOLO_IMGSZ = 320
SAM_IMGSZ = 640
KEYPOINT_CONFIDENCE = 0.5
MIN_MASK_AREA = 3000
USE_BF16 = True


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
        use_bf16=USE_BF16,
    )


def render(frame, jerseys, front_logo, back_logo):
    """Return the composited frame and the number of players that were painted."""
    canvas = frame.copy()
    painted = 0
    for jersey in jerseys:
        if int(np.count_nonzero(jersey.mask)) < MIN_MASK_AREA:
            continue
        torso = jersey.torso_points
        logo = back_logo if facing_2d(torso[:2], torso[2:]) < -0.3 else front_logo
        if overlay_logo(
            canvas,
            jersey.mask,
            torso,
            logo,
            frame,
        ):
            painted += 1
    return canvas, painted


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", type=Path, help="Input video file")
    parser.add_argument("output", type=Path, help="Output MP4 video file")
    args = parser.parse_args()

    args.input = args.input.expanduser().resolve()
    if not args.input.is_file():
        parser.error(f"Input video does not exist: {args.input}")
    args.output = args.output.expanduser().resolve()
    if args.output == args.input:
        parser.error("Output must differ from the input video")
    return args


def main() -> int:
    args = parse_args()
    logo = load_logo(DEFAULT_LOGO)
    back_logo = fit_blue_logo(logo)
    options = SegmentationOptions(
        keypoint_confidence=KEYPOINT_CONFIDENCE,
        use_person_mask=True,
        subtract_shorts=True,
    )

    cap = cv2.VideoCapture(str(args.input))
    writer = None
    count = 0
    saved = False
    can_display = True
    try:
        cv2.namedWindow("logo overlay | Q / Esc to quit", cv2.WINDOW_NORMAL)
    except cv2.error:
        can_display = False
        print("No GUI backend available; running headless.", flush=True)

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {args.input}")
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Video contains no readable frames")
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(source_fps) or source_fps <= 0:
            source_fps = 30.0
            print("Input FPS unavailable; output will use 30 FPS.", flush=True)

        print(
            f"Input: {args.input}\nDevice: {DEVICE}\n"
            f"YOLO: {YOLO_MODEL} | SAM2: {SAM_MODEL}\n"
            f"YOLO imgsz: {YOLO_IMGSZ} | SAM2 imgsz: {SAM_IMGSZ} | "
            f"BF16: {USE_BF16} | Logo: {DEFAULT_LOGO}\n"
            f"Source: {frame.shape[1]}x{frame.shape[0]}, {source_fps:.2f} FPS",
            flush=True,
        )

        pose_model, sam = init_models()
        print("Processing every frame at maximum speed. Ctrl+C / Q / Esc to stop.", flush=True)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            source_fps,
            (frame.shape[1], frame.shape[0]),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create output video: {args.output}")

        while True:
            result = process_frame(frame, pose_model, sam, options)
            overlaid, painted = render(frame, result.jerseys, logo, back_logo)
            count += 1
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
            saved = count > 0
        if can_display:
            cv2.destroyAllWindows()
        print(f"Processed {count} frames.", flush=True)
        if saved:
            print(f"Saved: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
