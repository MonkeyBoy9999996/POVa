#!/usr/bin/env python3
"""Paint the chest logo onto a single image with SAM 3D Body.

Run with the project's Python environment:

    python sam3d/overlay_image.py data/soccernet_closeups_998/images/0000.png /tmp/0000_sam3d.png

YOLO-Pose keeps the players whose torso is in frame, SAM 3D Body reconstructs
one MHR mesh per kept player, a chest UV table is built per facing in memory,
and ``sam3d.chest.paint_logo`` paints the logo through it.  Front-facing
players get the red BUT logo; back-facing players get an in-memory FIT-blue
variant.  Takes two positional arguments: the input image and the output image.
"""

import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "sam-3d-body"))

import cv2
import numpy as np
import torch

from core.compositing import fit_blue_logo
from core.paths import DEFAULT_LOGO
from sam3d.chest import chest_light, chest_window, paint_logo
from sam3d.detect import MIN_FACING_2D, detect, load_yolo
from sam3d.mesh import CHECKPOINTS, body_mesh, chest_tables, load_estimator


def reconstruct(estimator, faces, frame, boxes):
    """One MHR mesh per box; side-on players are dropped before painting.

    The boxes go in one at a time: batching several bodies costs more VRAM for
    the same speed, and a single call already peaks near the card's budget.
    A profile has no side to read, so its table would flip between front and
    back from frame to frame.
    """
    if not boxes:
        return []

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    people = []
    for box in boxes:
        # The estimator prints a debug line for every ndarray frame.
        with redirect_stdout(io.StringIO()):
            output = estimator.process_one_image(
                rgb,
                bboxes=box[None],
                inference_type="body",
            )[0]
        person = body_mesh(output, faces)
        if abs(person["frame"]["facing"]) < MIN_FACING_2D:
            continue
        person["area"] = float(np.prod(box[2:] - box[:2]))
        people.append(person)
    return people


def render(frame, people, faces, front_logo, back_logo):
    """Paint the logo on every player and return the frame."""
    if not people:
        return frame

    tables = chest_tables(people, faces)
    chest_mask = np.zeros(frame.shape[:2], bool)
    for person in people:
        window = chest_window(
            person["frame"], person["focal"], frame.shape[:2], person["cam_t"]
        )
        chest_mask[window] = True
    light = chest_light(frame, chest_mask)

    for person, table in zip(people, tables):
        logo = front_logo if person["frame"]["facing"] > 0 else back_logo
        frame = paint_logo(
            frame,
            person["vertices_cam"],
            faces,
            table,
            person["focal"],
            logo,
            vertex_normals=person["vertex_normals"],
            illumination=light,
        )
    return frame


def load_pipeline():
    """Check the assets and load the models once; reuse across images."""
    assets = (DEFAULT_LOGO, *CHECKPOINTS)
    missing = [str(path) for path in assets if not path.is_file()]
    if missing:
        raise RuntimeError(
            f"Missing {', '.join(missing)}; run ./install.sh for weights and "
            "python scripts/download_benchmark_videos.py for data/assets."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("SAM 3D Body's estimator requires CUDA.")

    logo = cv2.imread(str(DEFAULT_LOGO), cv2.IMREAD_UNCHANGED)
    if logo is None:
        raise RuntimeError(f"Cannot read logo: {DEFAULT_LOGO}")
    yolo = load_yolo()
    estimator, faces = load_estimator()
    return {
        "yolo": yolo,
        "estimator": estimator,
        "faces": faces,
        "front_logo": logo,
        "back_logo": fit_blue_logo(logo),
    }


def render_image(frame, pipeline):
    """Reconstruct and paint one BGR image; return (canvas, painted, detected)."""
    boxes = detect(pipeline["yolo"], frame)
    people = reconstruct(pipeline["estimator"], pipeline["faces"], frame, boxes)
    canvas = render(
        frame,
        people,
        pipeline["faces"],
        pipeline["front_logo"],
        pipeline["back_logo"],
    )
    return canvas, len(people), len(boxes)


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

    height, width = frame.shape[:2]
    print(
        f"Input: {args.input}\nLogo: {DEFAULT_LOGO}\n"
        f"Source: {width}x{height}",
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
