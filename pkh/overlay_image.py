#!/usr/bin/env python3
"""Render the chest logo onto a single image.

Run with the project's Python environment:

    python pkh/overlay_image.py data/soccernet_closeups_998/images/0000.png /tmp/0000_pkh.png

The VUT ``T`` symbol from ``data/assets/but_logo.png`` is projected onto the
chest of every segmented player using the torso quad.  Front-facing players get
the red logo; back-facing players get an in-memory FIT-blue variant (the same
``-0.3`` dead-band as the video pipeline).  Takes two positional arguments: the
input image and the output image.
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


def load_pipeline():
    """Load the shared models and logo once; reuse the result across images."""
    pose_model, sam = init_models()
    logo = load_logo(DEFAULT_LOGO)
    return {
        "pose_model": pose_model,
        "sam": sam,
        "options": SegmentationOptions(
            keypoint_confidence=KEYPOINT_CONFIDENCE,
            use_person_mask=True,
            subtract_shorts=True,
        ),
        "front_logo": logo,
        "back_logo": fit_blue_logo(logo),
    }


def render_image(frame, pipeline):
    """Segment and paint one BGR image; return (canvas, painted, detected)."""
    result = process_frame(
        frame, pipeline["pose_model"], pipeline["sam"], pipeline["options"]
    )
    canvas, painted = render(
        frame, result.jerseys, pipeline["front_logo"], pipeline["back_logo"]
    )
    return canvas, painted, len(result.jerseys)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", type=Path, help="Input image file")
    parser.add_argument("output", type=Path, help="Output image file")
    args = parser.parse_args()

    args.input = args.input.expanduser().resolve()
    if not args.input.is_file():
        parser.error(f"Input image does not exist: {args.input}")
    args.output = args.output.expanduser().resolve()
    if args.output == args.input:
        parser.error("Output must differ from the input image")
    return args


def main() -> int:
    args = parse_args()
    frame = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if frame is None:
        print(f"Cannot read image: {args.input}", flush=True)
        return 1

    try:
        pipeline = load_pipeline()
    except (FileNotFoundError, RuntimeError) as error:
        print(error, flush=True)
        return 1

    print(
        f"Input: {args.input}\nDevice: {DEVICE}\n"
        f"YOLO: {YOLO_MODEL} | SAM2: {SAM_MODEL}\n"
        f"YOLO imgsz: {YOLO_IMGSZ} | SAM2 imgsz: {SAM_IMGSZ} | "
        f"BF16: {USE_BF16} | Logo: {DEFAULT_LOGO}\n"
        f"Source: {frame.shape[1]}x{frame.shape[0]}",
        flush=True,
    )

    canvas, painted, detected = render_image(frame, pipeline)
    print(f"Detected {detected} player(s); painted {painted}.", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), canvas):
        print(f"Cannot write image: {args.output}", flush=True)
        return 1
    print(f"Saved: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
