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
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import torch

from core.paths import DEFAULT_LOGO, MODELS_DIR
from core.overlay import load_logo, overlay_logo
from core.segmentation import (
    SegmentationOptions,
    bf16_enabled as supports_bf16,
    init_sam as load_sam,
    init_yolo as load_yolo,
    process_image,
)

# -------------------------- Editable settings --------------------------
YOLO_MODEL = "yolo26n-pose.pt"
SAM_MODEL = "sam2.1_t.pt"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
YOLO_IMGSZ = 320
SAM_IMGSZ = 640
KEYPOINT_CONFIDENCE = 0.5
MIN_MASK_AREA = 3000
USE_BF16 = True
COMPILE = True
COMPILE_MODE = "default"
WARMUP_RUNS = 2

# -----------------------------------------------------------------------

FFMPEG_STATIC = Path("/tmp/opencode/ffmpeg-7.0.2-amd64-static/ffmpeg")


def _ffmpeg_bin() -> str | None:
    """Return an ffmpeg binary path if one is available, else ``None``."""
    binary = shutil.which("ffmpeg")
    if binary is not None:
        return binary
    if FFMPEG_STATIC.is_file():
        return str(FFMPEG_STATIC)
    return None


def _convert_to_h264(src: Path, dst: Path) -> None:
    """Transcode an mp4v file written by OpenCV to H.264 at ``dst``.

    OpenCV on this build cannot write H.264 directly (only mp4v opens), so we
    write mp4v to a temp file and remux/encode it with ffmpeg so the result is
    playable in players that require H.264 (e.g. VS Code).  If ffmpeg is not
    available, the mp4v file is moved to ``dst`` unchanged.
    """
    ffmpeg = _ffmpeg_bin()
    if ffmpeg is None:
        if src != dst:
            src.replace(dst)
        return
    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        str(dst),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode == 0 and dst.is_file():
        src.unlink(missing_ok=True)
    else:
        # Fallback: leave the mp4v file at the destination.
        if src != dst:
            src.replace(dst)


def bf16_enabled() -> bool:
    return supports_bf16(DEVICE, USE_BF16)


def init_models():
    pose_model = load_yolo(YOLO_MODEL, device=DEVICE)
    sam = load_sam(
        SAM_MODEL,
        device=DEVICE,
        imgsz=SAM_IMGSZ,
        compile_encoder=COMPILE,
        compile_mode=COMPILE_MODE,
    )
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
        compile_yolo=COMPILE,
        compile_mode=COMPILE_MODE,
    )


def render(frame, jerseys, logo, alpha, min_mask_area):
    """Return the composited frame and the number of players that were painted."""
    canvas = frame.copy()
    painted = 0
    for jersey in jerseys:
        if int(np.count_nonzero(jersey.mask)) < min_mask_area:
            continue
        result = overlay_logo(
            canvas,
            jersey.mask,
            jersey.torso_points,
            logo,
            frame,
            opacity=alpha,
        )
        if result is None:
            continue
        canvas = result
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
    writer_tmp = None
    count = painted_total = 0
    total_pipeline = total_overlay = 0.0
    loop_start = None
    window = "logo overlay | Q / Esc to quit"
    can_display = True
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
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
            f"Input: {args.video}\nDevice: {DEVICE}\nModels directory: {MODELS_DIR}\n"
            f"Mode: logo | asset: {DEFAULT_LOGO}\n"
            f"YOLO: {YOLO_MODEL} | SAM2: {SAM_MODEL}\n"
            f"YOLO imgsz: {YOLO_IMGSZ} | SAM2 imgsz: {SAM_IMGSZ} | "
            f"compile: {COMPILE} | BF16: {bf16_enabled()} | cleanup: True\n"
            f"Source: {frame.shape[1]}x{frame.shape[0]}, {source_fps:.2f} FPS",
            flush=True,
        )

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            writer_tmp = args.output.with_suffix(".tmp.mp4")
            writer = cv2.VideoWriter(
                str(writer_tmp),
                cv2.VideoWriter_fourcc(*"mp4v"),
                source_fps,
                (frame.shape[1], frame.shape[0]),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Cannot create output video: {writer_tmp}")

        pose_model, sam = init_models()
        print(f"Warming up on the first frame ({WARMUP_RUNS} runs)...", flush=True)
        for _ in range(WARMUP_RUNS):
            process_frame(frame, pose_model, sam, options)

        print(
            "Processing every frame at maximum speed. Ctrl+C / Q / Esc to stop.\n"
            "Pipeline time covers YOLO + SAM2 + overlay; display/output are extra.",
            flush=True,
        )

        last_report = loop_start = perf_counter()
        while True:
            start = perf_counter()
            result = process_frame(frame, pose_model, sam, options)
            overlaid, painted = render(
                frame,
                result.jerseys,
                logo,
                1.0,
                MIN_MASK_AREA,
            )
            elapsed = perf_counter() - start

            pipeline_seconds = result.pose_seconds + result.segmentation_seconds
            total_pipeline += pipeline_seconds
            total_overlay += elapsed - pipeline_seconds
            painted_total += painted
            count += 1
            if writer is not None:
                writer.write(overlaid)

            if can_display:
                cv2.imshow(window, overlaid)
                stop = (cv2.waitKey(1) & 0xFF) in (27, ord("q")) or (
                    cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                )
            else:
                stop = False

            now = perf_counter()
            if now - last_report >= 1.0:
                print(
                    f"Frame {count} | {count / (now - loop_start):.1f} FPS | "
                    f"painted {painted}/{len(result.jerseys)} | "
                    f"pipeline {pipeline_seconds * 1000:.1f} ms",
                    flush=True,
                )
                last_report = now
            if stop:
                break
            ok, frame = cap.read()
            if not ok:
                break
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        elapsed = perf_counter() - loop_start if loop_start is not None else 0.0
        cap.release()
        if writer is not None:
            writer.release()
            if writer_tmp is not None:
                _convert_to_h264(writer_tmp, args.output)
        if can_display:
            cv2.destroyAllWindows()
        if count:
            print(
                f"\nProcessed {count} frames | total {count / max(elapsed, 1e-9):.2f} FPS\n"
                f"Mean pipeline: {total_pipeline / count * 1000:.2f} ms | "
                f"overlay: {total_overlay / count * 1000:.2f} ms | "
                f"painted {painted_total / count:.1f} jerseys/frame",
                flush=True,
            )
            if args.output:
                print(f"Saved: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
