#!/usr/bin/env python3
"""Render every image in the 998 dataset with one chest-logo method.

This is the batch backend for ``scripts/render_images.sh``.  The per-image
CLIs (``pkh/overlay_image.py`` and friends) reload the models on every call,
which is fine for one image but far too slow for a dataset.  Here the models
load once and stay resident for the whole directory.

Outputs are flat: ``outputs/images/<stem>_<method>.png``, for example
``0000_pkh.png``.  Run all three methods with:

    ./scripts/render_images.sh
"""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import torch

from core.log import log

INPUT_DIR = ROOT / "data" / "soccernet_closeups_998" / "images"
OUTPUT_DIR = ROOT / "outputs" / "images"
METHODS = ("pkh", "sapiens2", "sam3d")
MODULES = {
    "pkh": "pkh.overlay_image",
    "sapiens2": "sapiens2.overlay_image",
    "sam3d": "sam3d.overlay_image",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    images = sorted(INPUT_DIR.glob("*.png"))
    if not images:
        log(f"No PNG images found in {INPUT_DIR}")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    module = importlib.import_module(MODULES[args.method])
    log(f"{args.method}: {len(images)} images -> {OUTPUT_DIR}")
    pipeline = module.load_pipeline()
    started = time.perf_counter()

    ok = 0
    errors = 0
    painted_total = 0
    try:
        for index, path in enumerate(images, 1):
            output = OUTPUT_DIR / f"{path.stem}_{args.method}{path.suffix}"
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                errors += 1
                log(f"[{index}/{len(images)}] {path.name}: cannot read image")
                continue

            try:
                canvas, painted, _ = module.render_image(frame, pipeline)
            except Exception as error:  # keep the batch alive; record the failure
                errors += 1
                log(f"[{index}/{len(images)}] {path.name}: {type(error).__name__}: {error}")
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                continue

            if not cv2.imwrite(str(output), canvas):
                errors += 1
                log(f"[{index}/{len(images)}] {path.name}: cannot write {output}")
                continue

            ok += 1
            painted_total += painted
            if index % 25 == 0 or index == len(images):
                elapsed = time.perf_counter() - started
                rate = index / elapsed if elapsed else 0.0
                remaining = (len(images) - index) / rate if rate else 0.0
                log(
                    f"[{index}/{len(images)}] {path.name}: painted {painted} | "
                    f"{rate:.2f} img/s | ETA {remaining / 60:.1f} min"
                )
    except KeyboardInterrupt:
        log("Stopped by user.")
        return 130

    elapsed = time.perf_counter() - started
    log(
        f"Done: {ok} ok, {errors} errors | {painted_total} player(s) painted | "
        f"{elapsed / 60:.1f} min"
    )
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
