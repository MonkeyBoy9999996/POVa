#!/usr/bin/env python3
"""Paint the chest logo onto a single image with YOLO-Pose and Sapiens2.

Front-facing players get the red BUT logo; back-facing players get an
in-memory FIT-blue variant of the same asset.

    python sapiens2/overlay_image.py INPUT.png OUTPUT.png
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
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


def load_pipeline():
    """Check the assets and load the models once; reuse across images."""
    assets = (DEFAULT_LOGO, Path(model_path(YOLO_MODEL)), *CHECKPOINTS)
    missing = [str(path) for path in assets if not path.is_file()]
    if missing:
        raise RuntimeError(
            f"Missing {', '.join(missing)}; run ./install.sh for weights and "
            "python scripts/download_benchmark_videos.py for data/assets."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Sapiens2 image overlay requires CUDA.")
    logo = load_logo()
    yolo = load_yolo()
    models, parking = load_models()
    return {
        "yolo": yolo,
        "models": models,
        "parking": parking,
        "front_logo": logo,
        "back_logo": fit_blue_logo(logo),
        "logo_aspect": logo.shape[1] / logo.shape[0],
    }


def render_image(frame, pipeline):
    """Reconstruct and paint one BGR image; return (canvas, painted, detected)."""
    people = reconstruct(
        pipeline["yolo"],
        pipeline["models"],
        frame,
        pipeline["logo_aspect"],
        pipeline["parking"],
    )
    if people is None:
        park_models(pipeline["models"])
        pipeline["parking"] = True
        log("GPU memory limited; parking inactive models on CPU and retrying image.")
        people = reconstruct(
            pipeline["yolo"],
            pipeline["models"],
            frame,
            pipeline["logo_aspect"],
            pipeline["parking"],
        )
    canvas, painted = render(
        frame, people, pipeline["front_logo"], pipeline["back_logo"]
    )
    return canvas, painted, len(people)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", type=Path, help="Input image file")
    parser.add_argument("output", type=Path, help="Output image file")
    args = parser.parse_args()
    args.input = args.input.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    if not args.input.is_file():
        parser.error(f"Input image does not exist: {args.input}")
    if args.input == args.output:
        parser.error("Output must differ from the input image")
    return args


def main():
    args = parse_args()
    frame = cv2.imread(str(args.input), cv2.IMREAD_COLOR)
    if frame is None:
        log(f"Cannot read image: {args.input}")
        return 1

    try:
        pipeline = load_pipeline()
    except (FileNotFoundError, RuntimeError) as error:
        log(error)
        return 1

    height, width = frame.shape[:2]
    log(f"Input: {args.input}")
    log(f"Source: {width}x{height} | {DEVICE}")

    canvas, painted, detected = render_image(frame, pipeline)
    log(f"Detected {detected} player(s); painted {painted}.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), canvas):
        log(f"Cannot write image: {args.output}")
        return 1
    log(f"Saved: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
