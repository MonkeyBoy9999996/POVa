#!/usr/bin/env python3
"""Paint the chest logo onto every frame of a video with SAM 3D Body.

Run with the project's Python environment:

    python sam3d/overlay_video.py data/input_videos/bellingham_vazquez.mp4 /tmp/bellingham_sam3d.mp4

Each frame goes through the same four stages as the notebook: YOLO-Pose keeps
the players whose torso is in frame, SAM 3D Body reconstructs one MHR mesh per
kept player, a chest UV table is built per facing in memory and reused, and
``sam3d.chest.paint_logo`` paints the logo through it.  Front-facing players
get the red BUT logo; back-facing players get an in-memory FIT-blue variant.
Takes two positional arguments: the input video file and the output video file
to write.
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

    assets = (DEFAULT_LOGO, *CHECKPOINTS)
    missing = [str(path) for path in assets if not path.is_file()]
    if missing:
        print(
            f"Missing {', '.join(missing)}; run ./install.sh for weights and "
            "python scripts/download_benchmark_videos.py for data/assets.",
            flush=True,
        )
        return 1
    if not torch.cuda.is_available():
        print("SAM 3D Body's estimator requires CUDA.", flush=True)
        return 1

    logo = cv2.imread(str(DEFAULT_LOGO), cv2.IMREAD_UNCHANGED)
    if logo is None:
        print(f"Cannot read logo: {DEFAULT_LOGO}", flush=True)
        return 1
    back_logo = fit_blue_logo(logo)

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
            print("Input FPS unavailable; output will use 30 FPS.", flush=True)
        height, width = frame.shape[:2]
        print(
            f"Input: {args.input}\nLogo: {DEFAULT_LOGO}\n"
            f"Source: {width}x{height}, {fps:.2f} FPS",
            flush=True,
        )

        yolo = load_yolo()
        estimator, faces = load_estimator()
        print("Processing every frame. Ctrl+C to stop.", flush=True)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create output video: {args.output}")

        while True:
            people = reconstruct(estimator, faces, frame, detect(yolo, frame))
            writer.write(render(frame, people, faces, logo, back_logo))
            count += 1
            if count % 30 == 0:
                print(f"Frame {count} | painted {len(people)}", flush=True)
            ok, frame = cap.read()
            if not ok:
                break
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        print(f"Processed {count} frames.", flush=True)
        if count:
            print(f"Saved: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
