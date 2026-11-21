#!/usr/bin/env python3
"""Build randomized A/B/C comparison videos for the human evaluation.

For every benchmark clip, the three method renders are placed left to right in
a random order. Each panel gets a burnt-in ``A``, ``B`` or ``C`` label, and the
clip -> panel -> method mapping is written to ``outputs/grid_key.md``. Keep the
key away from raters; the videos themselves reveal nothing about the method.

Run after ``scripts/render_videos.sh`` has produced
``outputs/<clip>_{pkh,sapiens2,sam3d}.mp4``, or run this script directly:

    python scripts/make_comparison_grids.py
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
METHODS = ("pkh", "sapiens2", "sam3d")
LABELS = ("A", "B", "C")
CLIPS = (
    "bellingham",
    "bellingham_vazquez",
    "lewandowski",
    "ronaldo",
    "salah",
)


def label_panel(panel: np.ndarray, label: str) -> np.ndarray:
    """Draw a large white letter on a black box in the panel's top-left corner."""
    panel = panel.copy()
    height, width = panel.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.9, width / 600.0)
    thickness = max(3, int(round(scale * 2)))
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, scale, thickness
    )
    pad = max(10, width // 100)
    cv2.rectangle(
        panel,
        (0, 0),
        (text_width + 2 * pad, text_height + baseline + 2 * pad),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        panel,
        label,
        (pad, pad + text_height),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
    return panel


def open_videos(paths: list[Path]) -> list[cv2.VideoCapture]:
    caps: list[cv2.VideoCapture] = []
    try:
        for path in paths:
            cap = cv2.VideoCapture(str(path))
            if not cap.isOpened():
                raise SystemExit(f"Cannot open {path}")
            caps.append(cap)
    except BaseException:
        for cap in caps:
            cap.release()
        raise
    return caps


def build_grid(
    clip: str,
    paths: list[Path],
    order: list[str],
    output: Path,
) -> int:
    """Stack the three renders and return the number of frames written."""
    caps = open_videos(paths)
    writer: cv2.VideoWriter | None = None
    try:
        sizes = [
            (
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
            for cap in caps
        ]
        if len(set(sizes)) != 1:
            raise SystemExit(f"{clip}: renders have different sizes: {sizes}")
        width, height = sizes[0]

        fps = caps[0].get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
            print(f"    warning: {clip}: FPS unavailable, writing 30 FPS")

        writer = cv2.VideoWriter(
            str(output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (3 * width, height),
        )
        if not writer.isOpened():
            raise SystemExit(f"Cannot create {output}")

        written = 0
        while True:
            panels = []
            ended = 0
            for cap in caps:
                ok, frame = cap.read()
                if not ok:
                    ended += 1
                    panels.append(None)
                else:
                    panels.append(frame)

            if ended == len(caps):
                break
            if ended:
                print(
                    f"    warning: {clip}: renders end at different frames; "
                    f"stopping after {written}"
                )
                break

            grid = np.hstack(
                [label_panel(panel, label) for panel, label in zip(panels, LABELS)]
            )
            writer.write(grid)
            written += 1
    finally:
        for cap in caps:
            cap.release()
        if writer is not None:
            writer.release()

    if written == 0:
        raise SystemExit(f"{clip}: no frames were read from {paths}")
    print(f"    {' -> '.join(order)}  ({written} frames, {output.name})")
    return written


def main() -> int:
    key_path = OUTPUT_DIR / "grid_key.md"
    key_path.unlink(missing_ok=True)

    mappings: list[tuple[str, list[str]]] = []
    for clip in CLIPS:
        renders = {
            method: OUTPUT_DIR / f"{clip}_{method}.mp4" for method in METHODS
        }
        missing = [str(path) for path in renders.values() if not path.is_file()]
        if missing:
            raise SystemExit(
                "Missing renders: " + ", ".join(missing)
                + "\nRun scripts/render_videos.sh first."
            )

        order = list(METHODS)
        random.shuffle(order)
        output = OUTPUT_DIR / f"{clip}_grid.mp4"
        build_grid(clip, [renders[method] for method in order], order, output)
        mappings.append((clip, order))

    lines = [
        "# A/B/C grid key",
        "",
        "Randomized panel order. Keep this file away from raters.",
        "",
        "| Clip | A | B | C |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {clip} | {order[0]} | {order[1]} | {order[2]} |"
        for clip, order in mappings
    ]
    key_path.write_text("\n".join(lines) + "\n")
    print(f"key -> {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
