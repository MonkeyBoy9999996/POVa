#!/usr/bin/env python3
"""Preview YOLO + SAM2 jersey masks on every video frame, as fast as possible.

Run with the project's Python environment:
    python video_segmentation.py /path/to/video.mp4
    python video_segmentation.py /path/to/video.mp4 --output masked.mp4
    python video_segmentation.py /path/to/video.mp4 --no-display --max-frames 30

Edit the settings below to select models, inference sizes, or compilation.
Frames are processed independently using ``segment_jerseys`` from
``utils/segment_jerseys.py`` (shared with the notebook). There is no tracking,
temporal smoothing, frame skipping, or playback FPS cap.
Optional output uses the input video's FPS, independently of processing speed.
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import SAM, YOLO

from model_paths import MODELS_DIR, model_path

from utils.segment_jerseys import segment_jerseys

# -------------------------- Editable settings --------------------------
YOLO_MODEL = "yolo26n-pose.pt"
SAM_MODEL = "sam2.1_t.pt"
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
# Internal resize targets; predictors map prompts/results to original frame coordinates.
YOLO_IMGSZ = 320
SAM_IMGSZ = 640
KEYPOINT_CONFIDENCE = 0.5
OVERLAY_ALPHA = 0.5

# Fast default: direct jersey prediction. Enable the SAM2 cleanup passes
# separately when their quality gain is needed.
USE_PERSON_MASK = False
SUBTRACT_SHORTS = False
USE_BF16 = True  # CUDA mixed precision; automatically falls back if unsupported.

# Compile each model once, before processing. Initial warmup may take minutes.
# Try "default" first; then benchmark "reduce-overhead" if desired.
COMPILE_YOLO = True
COMPILE_SAM_ENCODER = True
COMPILE_MODE = "default"
WARMUP_RUNS = 2
# -----------------------------------------------------------------------

WINDOW = "YOLO + SAM2 jerseys | Q / Esc to quit"


def init_yolo() -> YOLO:
    return YOLO(model_path(YOLO_MODEL), verbose=False)


def init_sam() -> SAM:
    sam = SAM(model_path(SAM_MODEL))
    # Keep a predictor so all prompts for one frame reuse its image embedding.
    predictor_class = sam.task_map["segment"]["predictor"]
    predictor = predictor_class(
        overrides={
            "model": model_path(SAM_MODEL),
            "device": DEVICE,
            "imgsz": SAM_IMGSZ,
            "save": False,
            "verbose": False,
        }
    )
    predictor.setup_model(sam.model)
    sam.predictor = predictor
    # Compile feature extraction only; prompt decoding and mask cleanup stay separate.
    # Compilation is lazy: the first encoder call performs the actual compilation.
    if COMPILE_SAM_ENCODER:
        encoder = predictor.model.image_encoder
        encoder.forward = torch.compile(encoder.forward, mode=COMPILE_MODE)
    return sam


def bf16_enabled() -> bool:
    return (
        USE_BF16
        and torch.device(DEVICE).type == "cuda"
        and torch.cuda.is_bf16_supported()
    )


def synchronize() -> None:
    # CUDA launches are asynchronous; timings must wait for completed GPU work.
    if torch.device(DEVICE).type == "cuda":
        torch.cuda.synchronize(torch.device(DEVICE))


@torch.inference_mode()
def process_frame(frame, pose_model, sam):
    """Return masks and synchronized YOLO / segmentation timings in seconds."""
    synchronize()
    start = perf_counter()
    pose = pose_model.predict(
        frame,
        device=DEVICE,
        imgsz=YOLO_IMGSZ,
        verbose=False,
        save=False,
        compile=COMPILE_MODE if COMPILE_YOLO else False,
    )[0]
    synchronize()
    after_pose = perf_counter()
    # Autocast uses BF16 for eligible SAM2 operations; weights remain FP32.
    # Cover both image encoding and prompted mask inference with this context.
    precision = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if bf16_enabled()
        else nullcontext()
    )
    with precision:
        jerseys = segment_jerseys(frame, pose, sam, USE_PERSON_MASK, SUBTRACT_SHORTS)
    synchronize()
    end = perf_counter()
    return jerseys, after_pose - start, end - after_pose


def draw_overlay(frame, jerseys, text):
    overlay = frame.copy()
    if jerseys:
        # Union avoids repeatedly darkening pixels where predicted masks overlap.
        mask = np.logical_or.reduce(jerseys)
        overlay[mask] = (
            (1 - OVERLAY_ALPHA) * overlay[mask] + OVERLAY_ALPHA * np.array([0, 255, 0])
        ).astype(np.uint8)
    # Black outlines under white text keep statistics readable on any jersey.
    for row, line in enumerate(text):
        point = (12, 28 + row * 28)
        cv2.putText(
            overlay,
            line,
            point,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            overlay,
            line,
            point,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return overlay


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("video", type=Path, help="Input video file")
    # https://www.shutterstock.com/video/clip-4094757293-kylian-mbapp%C3%A9-during-uefa-nations-league-football?trackingId=fd3a0e45-3bb0-4ea4-8ba7-bd19f3e1758c&listId=suggestedContent+-+relatedVideos
    # https://www.shutterstock.com/video/clip-4072038567-lucas-beraldo-during-french-ligue-1-football?trackingId=75855730-c399-4650-9767-ce124650e519&listId=suggestedContent+-+relatedVideos
    parser.add_argument(
        "--output", type=Path, help="Optional MP4 output with jersey overlay"
    )
    parser.add_argument(
        "--no-display", action="store_true", help="Run without an OpenCV window"
    )
    parser.add_argument(
        "--max-frames", type=int, help="Stop after this many processed frames"
    )
    args = parser.parse_args()
    args.video = args.video.expanduser().resolve()
    if not args.video.is_file():
        parser.error(f"Video does not exist: {args.video}")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if args.output:
        args.output = args.output.expanduser().resolve()
        if args.output == args.video:
            parser.error("Output must differ from the input video")
        if args.output.exists():
            parser.error(f"Output already exists: {args.output}")
    return args


def main() -> int:
    args = parse_args()
    cap = cv2.VideoCapture(str(args.video))
    writer = None
    count = 0
    total_pose = total_sam = 0.0
    loop_start = None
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
            f"Models directory: {MODELS_DIR}\n"
            f"YOLO: {YOLO_MODEL} | SAM2: {SAM_MODEL}\n"
            f"Compile YOLO: {COMPILE_YOLO} | SAM2 encoder: {COMPILE_SAM_ENCODER}\n"
            f"SAM2 precision: {'BF16 mixed' if bf16_enabled() else 'FP32'} | "
            f"person mask: {USE_PERSON_MASK} | subtract shorts: {SUBTRACT_SHORTS}\n"
            f"Source: {frame.shape[1]}x{frame.shape[0]}, {source_fps:.2f} FPS",
            flush=True,
        )
        pose_model, sam = init_yolo(), init_sam()
        print(f"Warming up on the first frame ({WARMUP_RUNS} runs)...", flush=True)
        # Exclude startup/compilation from FPS; process this frame again below.
        for _ in range(WARMUP_RUNS):
            process_frame(frame, pose_model, sam)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            # Source FPS controls saved playback speed, independently of runtime.
            writer = cv2.VideoWriter(
                str(args.output),
                cv2.VideoWriter_fourcc(*"mp4v"),
                source_fps,
                (frame.shape[1], frame.shape[0]),
            )
            if not writer.isOpened():
                raise RuntimeError(f"Cannot create output video: {args.output}")
        if not args.no_display:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        print(
            "Processing every frame at maximum speed. Ctrl+C / Q / Esc to stop.\n"
            "Pipeline FPS excludes overlay/display/output; total FPS includes them.\n"
            "Model loading and warmup are excluded from both.",
            flush=True,
        )
        # Pipeline FPS averages the last 30 frames. Total FPS uses loop wall
        # time, including decoding, overlays, display, and output writing.
        durations = deque(maxlen=30)
        last_report = loop_start = perf_counter()
        while True:
            jerseys, pose_seconds, sam_seconds = process_frame(frame, pose_model, sam)
            total_pose += pose_seconds
            total_sam += sam_seconds
            count += 1
            durations.append(pose_seconds + sam_seconds)
            pipeline_fps = len(durations) / max(sum(durations), 1e-9)
            overlay = draw_overlay(
                frame,
                jerseys,
                [
                    f"Pipeline: {pipeline_fps:.1f} FPS | frame {count} | jerseys: {len(jerseys)}",
                    f"YOLO: {pose_seconds * 1000:.1f} ms | SAM2 + masks: {sam_seconds * 1000:.1f} ms",
                ],
            )
            if writer is not None:
                writer.write(overlay)
            stop = False
            if not args.no_display:
                # waitKey pumps GUI events; 1 ms does not impose source playback FPS.
                cv2.imshow(WINDOW, overlay)
                stop = (cv2.waitKey(1) & 0xFF) in (
                    27,
                    ord("q"),
                ) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
            now = perf_counter()
            if now - last_report >= 1.0:
                print(
                    f"Frame {count} | pipeline {pipeline_fps:.1f} FPS | "
                    f"total {count / (now - loop_start):.1f} FPS | "
                    f"jerseys {len(jerseys)}",
                    flush=True,
                )
                last_report = now
            if stop or (args.max_frames is not None and count >= args.max_frames):
                break
            # Read frames in order; slow processing never skips source frames.
            ok, frame = cap.read()
            if not ok:
                break
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        elapsed = perf_counter() - loop_start if loop_start is not None else 0.0
        # Clean up on interruption/errors too; releasing the writer finalizes MP4.
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        if count:
            print(
                f"\nProcessed {count} frames | total {count / max(elapsed, 1e-9):.2f} FPS\n"
                f"Mean YOLO: {total_pose / count * 1000:.2f} ms | "
                f"SAM2 + masks: {total_sam / count * 1000:.2f} ms\n"
                f"Mean pipeline: {count / max(total_pose + total_sam, 1e-9):.2f} FPS",
                flush=True,
            )
            if args.output:
                print(f"Saved: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
