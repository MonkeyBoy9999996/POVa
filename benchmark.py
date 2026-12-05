#!/usr/bin/env python3
"""Benchmark the three active chest-logo pipelines on one video.

Each method is loaded, run over the same clip, and unloaded before the next
method starts, so GPU memory is not shared between measurements.  Model loading
and frame processing are timed separately; video decoding is outside the timed
region because it is file I/O, not model work.  CUDA is synchronized on both
sides of every timed region so asynchronous kernels cannot skew the result.

Examples:
    python benchmark.py
    python benchmark.py data/input_videos/salah.mp4 --max-frames 30
    python benchmark.py --json benchmark.json --markdown benchmark.md
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SAM3D_THIRD_PARTY = PROJECT_ROOT / "third_party" / "sam-3d-body"
if str(SAM3D_THIRD_PARTY) not in sys.path:
    sys.path.insert(0, str(SAM3D_THIRD_PARTY))

import cv2
import torch

from core.compositing import fit_blue_logo, load_logo
from core.paths import DEFAULT_LOGO

DEFAULT_VIDEO = PROJECT_ROOT / "data" / "input_videos" / "ronaldo.mp4"
METHODS = ("pkh", "sapiens2", "sam3d")


def synchronize() -> None:
    """Wait for queued CUDA work so the wall-clock timer sees the real cost."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def iter_frames(video: Path, max_frames: int | None):
    """Yield decoded BGR frames, stopping after ``max_frames`` when given."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    try:
        count = 0
        while max_frames is None or count < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            count += 1
            yield frame
    finally:
        capture.release()


def video_info(video: Path) -> dict:
    """Resolution, source FPS, and frame count for the report header."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    try:
        return {
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": capture.get(cv2.CAP_PROP_FPS),
            "frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
    finally:
        capture.release()


def time_frames(video: Path, max_frames: int | None, process) -> tuple[int, float]:
    """Run ``process`` on every frame and return (frame count, seconds)."""
    total = 0.0
    frames = 0
    synchronize()
    for frame in iter_frames(video, max_frames):
        synchronize()
        start = time.perf_counter()
        process(frame)
        synchronize()
        total += time.perf_counter() - start
        frames += 1
    return frames, total


def benchmark_pkh(video: Path, max_frames: int | None) -> tuple[int, float, float]:
    import pkh.overlay_video as pipeline

    synchronize()
    start = time.perf_counter()
    logo = pipeline.load_logo(DEFAULT_LOGO)
    back_logo = fit_blue_logo(logo)
    options = pipeline.SegmentationOptions(
        keypoint_confidence=pipeline.KEYPOINT_CONFIDENCE,
        use_person_mask=True,
        subtract_shorts=True,
    )
    pose_model, sam = pipeline.init_models()
    synchronize()
    load_seconds = time.perf_counter() - start

    def process(frame):
        result = pipeline.process_frame(frame, pose_model, sam, options)
        pipeline.render(frame, result.jerseys, logo, back_logo)

    frames, process_seconds = time_frames(video, max_frames, process)
    return frames, load_seconds, process_seconds


def benchmark_sapiens2(video: Path, max_frames: int | None) -> tuple[int, float, float]:
    import sapiens2.overlay_video as pipeline

    synchronize()
    start = time.perf_counter()
    logo = pipeline.load_logo()
    back_logo = fit_blue_logo(logo)
    logo_aspect = logo.shape[1] / logo.shape[0]
    yolo = pipeline.load_yolo()
    models, parking = pipeline.load_models()
    synchronize()
    load_seconds = time.perf_counter() - start

    def process(frame):
        nonlocal parking
        people = pipeline.reconstruct(yolo, models, frame, logo_aspect, parking)
        if people is None:
            pipeline.park_models(models)
            parking = True
            people = pipeline.reconstruct(yolo, models, frame, logo_aspect, parking)
        pipeline.render(frame, people, logo, back_logo)

    frames, process_seconds = time_frames(video, max_frames, process)
    return frames, load_seconds, process_seconds


def benchmark_sam3d(video: Path, max_frames: int | None) -> tuple[int, float, float]:
    import sam3d.overlay_video as pipeline

    synchronize()
    start = time.perf_counter()
    logo = load_logo(DEFAULT_LOGO)
    back_logo = fit_blue_logo(logo)
    yolo = pipeline.load_yolo()
    estimator, faces = pipeline.load_estimator()
    synchronize()
    load_seconds = time.perf_counter() - start

    def process(frame):
        boxes = pipeline.detect(yolo, frame)
        people = pipeline.reconstruct(estimator, faces, frame, boxes)
        pipeline.render(frame, people, faces, logo, back_logo)

    frames, process_seconds = time_frames(video, max_frames, process)
    return frames, load_seconds, process_seconds


BENCHMARKS = {
    "pkh": benchmark_pkh,
    "sapiens2": benchmark_sapiens2,
    "sam3d": benchmark_sam3d,
}


def run_method(name: str, video: Path, max_frames: int | None) -> dict:
    frames, load_seconds, process_seconds = BENCHMARKS[name](video, max_frames)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "method": name,
        "frames": frames,
        "load_seconds": load_seconds,
        "process_seconds": process_seconds,
        "total_seconds": load_seconds + process_seconds,
        "ms_per_frame": 1000.0 * process_seconds / frames if frames else 0.0,
        "fps": frames / process_seconds if process_seconds else 0.0,
    }


def print_table(results: list[dict]) -> None:
    header = (
        f"{'Method':<9} {'Load (s)':>9} {'Process (s)':>12} {'Total (s)':>10} "
        f"{'Frames':>7} {'ms/frame':>10} {'FPS':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in results:
        print(
            f"{row['method']:<9} {row['load_seconds']:>9.2f} "
            f"{row['process_seconds']:>12.2f} {row['total_seconds']:>10.2f} "
            f"{row['frames']:>7d} {row['ms_per_frame']:>10.1f} {row['fps']:>8.2f}"
        )


def markdown_report(payload: dict) -> str:
    info = payload["video_info"]
    lines = [
        "# Pipeline benchmark",
        "",
        f"- Video: `{payload['video']}`",
        f"- Resolution: {info['width']}x{info['height']}, source {info['fps']:.2f} FPS",
        f"- Device: {payload['device']}",
        f"- Frame limit: {payload['max_frames'] if payload['max_frames'] else 'none'}",
        "",
        "| Method | Load (s) | Process (s) | Total (s) | Frames | ms/frame | FPS |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["results"]:
        lines.append(
            f"| `{row['method']}` | {row['load_seconds']:.2f} | "
            f"{row['process_seconds']:.2f} | {row['total_seconds']:.2f} | "
            f"{row['frames']} | {row['ms_per_frame']:.1f} | {row['fps']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "video",
        nargs="?",
        type=Path,
        default=DEFAULT_VIDEO,
        help=f"Input clip (default: {DEFAULT_VIDEO.relative_to(PROJECT_ROOT)})",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        metavar="N",
        help="Process only the first N frames of the clip",
    )
    parser.add_argument(
        "--json", type=Path, default=None, metavar="PATH", help="Write results as JSON"
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        default=None,
        metavar="PATH",
        help="Write results as a Markdown table",
    )
    args = parser.parse_args()
    args.video = args.video.expanduser().resolve()
    if not args.video.is_file():
        parser.error(f"Input video does not exist: {args.video}")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be greater than zero")
    return args


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; run this benchmark on the GPU machine.")

    info = video_info(args.video)
    device = torch.cuda.get_device_name(0)
    print(f"Video: {args.video}")
    print(
        f"Resolution: {info['width']}x{info['height']}, "
        f"source {info['fps']:.2f} FPS, {info['frames']} frames"
    )
    print(f"Device: {device}")
    if args.max_frames is not None:
        print(f"Frame limit: {args.max_frames}")

    results = []
    for name in METHODS:
        print(f"\nRunning {name} ...", flush=True)
        row = run_method(name, args.video, args.max_frames)
        if row["frames"] == 0:
            raise RuntimeError(f"{name} processed no frames")
        results.append(row)
        print(f"  done: {row['frames']} frames", flush=True)

    print("\nSummary")
    print_table(results)

    payload = {
        "video": str(args.video),
        "video_info": info,
        "device": device,
        "max_frames": args.max_frames,
        "results": results,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\nWrote {args.json}")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown_report(payload))
        print(f"Wrote {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
