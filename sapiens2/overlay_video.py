#!/usr/bin/env python3
"""Paint the chest logo onto every video frame with YOLO-Pose and Sapiens2.

Front-facing players get the red BUT logo; back-facing players get an
in-memory FIT-blue variant of the same asset.

    python sapiens2/overlay_video.py INPUT.mp4 OUTPUT.mp4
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
from core.paths import DEFAULT_LOGO, model_path
from core.log import log
from sapiens2.chest import UPPER_CLOTHING, load_logo, map_chest, overlay_logo
from sapiens2.detect import YOLO_MODEL, detect, load_yolo
from sapiens2.inference import CHECKPOINTS, DEVICE, load_models, park_models, predict_people


def reconstruct(yolo, models, frame, logo_aspect, parking):
    """Infer each accepted crop and build its visible chest UV map."""
    try:
        detections = detect(yolo, frame)
        if not detections:
            return []
        crops = []
        for person in detections:
            x0, y0, x1, y1 = person["box"]
            crops.append(frame[y0:y1, x0:x1])
        labels, points = predict_people(models, crops, parking)
        people = []
        for person, crop, classes, xyz in zip(detections, crops, labels, points):
            try:
                table = map_chest(xyz, classes, person["keypoints"], logo_aspect=logo_aspect)
            except ValueError:
                continue
            people.append(dict(person, crop=crop, mask=classes == UPPER_CLOTHING, table=table))
        return people
    except torch.cuda.OutOfMemoryError:
        if parking:
            raise
        # Leave the failed frame first so its CUDA tensors can be released.
        return None


def render(frame, people, front_logo, back_logo):
    canvas = frame.copy()
    painted = 0
    for person in sorted(people, key=lambda person: person["score"]):
        x0, y0, x1, y1 = person["box"]
        logo = front_logo if person["table"]["side"] > 0 else back_logo
        painted += int(overlay_logo(
            canvas[y0:y1, x0:x1], person["table"], logo,
            reference=person["crop"], jersey_mask=person["mask"],
        ))
    return canvas, painted


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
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
    assets = (DEFAULT_LOGO, Path(model_path(YOLO_MODEL)), *CHECKPOINTS)
    missing = [str(path) for path in assets if not path.is_file()]
    if missing:
        log(
            f"Missing {', '.join(missing)}; run ./install.sh for weights and "
            "python scripts/download_benchmark_videos.py for data/assets."
        )
        return 1
    if not torch.cuda.is_available():
        log("Sapiens2 video overlay requires CUDA.")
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
        back_logo = fit_blue_logo(logo)
        logo_aspect = logo.shape[1] / logo.shape[0]
        yolo = load_yolo()
        models, parking = load_models()
        log(f"Input: {args.input}")
        log(f"Source: {width}x{height}, {fps:.2f} FPS | {DEVICE}")
        log("Processing every frame. Ctrl+C to stop.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create output video: {args.output}")
        while True:
            people = reconstruct(yolo, models, frame, logo_aspect, parking)
            if people is None:
                park_models(models)
                parking = True
                log("GPU memory limited; parking inactive models on CPU and retrying frame.")
                people = reconstruct(yolo, models, frame, logo_aspect, parking)
            overlaid, painted = render(frame, people, logo, back_logo)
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
