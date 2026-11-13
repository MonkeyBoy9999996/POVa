#!/usr/bin/env python3
"""Download five short broadcast football celebration clips and the VUT logo.

Videos
------
Only the H.264 MP4 video stream is fetched so OpenCV decodes it directly and no
ffmpeg merge is needed. Each file is verified with ``ffprobe`` after download.
Clips are written to ``data/input_videos/<name>.mp4``:

    python scripts/download_benchmark_videos.py
    python scripts/download_benchmark_videos.py --only salah --force

VUT logo
--------
Downloads the official square red-and-white VUT ``T`` symbol (with Wikimedia
Commons ``File:BUT_EN.svg`` as a fallback) and saves a clean edge-to-edge
512 x 512 PNG at ``data/assets/but_logo.png``.

Existing files are skipped unless ``--force`` is given.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
INPUT_DIR = DATA_DIR / "input_videos"
ASSETS_DIR = DATA_DIR / "assets"
BIN_DIR = DATA_DIR / ".bin"

# Short, continuous broadcast celebration clips (5-10 s, one or a few players
# large in frame), not compilations or scene packs.
CLIPS = {
    "ronaldo": {
        "url": "https://www.youtube.com/watch?v=6rIHOdckoQw",
        "expected_seconds": 9,
    },
    "bellingham": {
        "url": "https://www.youtube.com/watch?v=shh5QQCaOTo",
        "expected_seconds": 9,
    },
    "bellingham_vazquez": {
        "url": "https://www.youtube.com/watch?v=6Mo-dVrTMiE",
        "expected_seconds": 5,
    },
    "salah": {
        "url": "https://www.youtube.com/watch?v=PCJOlMUaAp4",
        "expected_seconds": 5,
    },
    "lewandowski": {
        "url": "https://www.youtube.com/watch?v=HTw4a0kaquE",
        "expected_seconds": 6,
    },
}

# H.264 MP4 video only; YouTube's AV1 streams are not decodable by OpenCV here.
FORMAT = (
    "bestvideo[ext=mp4][vcodec^=avc1]/"
    "bestvideo[ext=mp4]/best[ext=mp4]/best"
)

# VUT logo settings.
VUT_SQUARE_ICON_URL = (
    "https://play-lh.googleusercontent.com/"
    "yOd0DdA59OHkVwZoD65LIhDTPAWAgdIwgf7W-uQznAxqoWH9tNgct7f5GXianfSHwSWQMUbPikGOguyJBbD3Yg"
)
VUT_SYMBOL_SVG_URL = "https://upload.wikimedia.org/wikipedia/commons/e/e5/BUT_EN.svg"
BUT_LOGO_OUT = ASSETS_DIR / "but_logo.png"
LOGO_SIZE = 512


def find_ytdlp() -> Path:
    """Return the standalone yt-dlp binary, downloading it into data/.bin once."""
    name = "yt-dlp.exe" if sys.platform.startswith("win") else "yt-dlp"
    binary = BIN_DIR / name
    if binary.is_file():
        return binary
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/yt-dlp/yt-dlp/releases/latest/download/{name}"
    print(f"Downloading yt-dlp from {url} ...", flush=True)
    urllib.request.urlretrieve(url, str(binary))
    if not sys.platform.startswith("win"):
        binary.chmod(0o755)
    return binary


def fetch(url: str, attempts: int = 6, timeout: int = 120) -> bytes:
    """Fetch ``url`` with retries on 429/503 rate limits."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "POVa-jersey-overlay/1.0 (student project)"}
    )
    last_error = None
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except Exception as error:  # noqa: BLE001 - surface last error below
            last_error = error
            if (
                isinstance(error, urllib.error.HTTPError)
                and error.code in (429, 503)
                and attempt + 1 < attempts
            ):
                import time

                time.sleep(3.0 * (attempt + 1))
                continue
            break
    raise RuntimeError(f"Could not fetch {url}: {last_error}")


def ffprobe(path: Path) -> dict:
    """Return ffprobe stream/format JSON for ``path``."""
    ffprobe_bin = shutil.which("ffprobe")
    if ffprobe_bin is None:
        raise SystemExit("ffprobe is not installed; cannot verify the download")
    command = [
        ffprobe_bin,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,nb_frames,duration",
        "-show_entries",
        "format=duration,size",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def describe(path: Path) -> str:
    """Human readable summary; falls back to OpenCV when ffprobe is unavailable."""
    try:
        info = ffprobe(path)
        stream = info["streams"][0]
        fmt = info.get("format", {})
        width = int(stream.get("width", 0))
        height = int(stream.get("height", 0))
        codec = stream.get("codec_name", "?")
        frames = stream.get("nb_frames")
        if frames in (None, "N/A"):
            cap = cv2.VideoCapture(str(path))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
            cap.release()
        else:
            frames = int(frames)
        fps_raw = stream.get("r_frame_rate", "0/1")
        try:
            num, den = fps_raw.split("/")
            fps = float(num) / float(den) if float(den) else 0.0
        except ValueError:
            fps = 0.0
        seconds = frames / fps if fps else float(fmt.get("duration", 0) or 0)
        size_mb = int(fmt.get("size", 0)) / (1024 * 1024)
        return (
            f"{width}x{height}, {codec}, {frames} frames, "
            f"{seconds:.1f}s @ {fps:.1f} FPS, {size_mb:.1f} MiB"
        )
    except Exception:
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return "not readable"
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return f"{width}x{height}, {frames} frames, {frames / fps:.1f}s @ {fps:.1f} FPS (ffprobe unavailable)"


# ---------------------------------------------------------------------------
# VUT logo preparation
# ---------------------------------------------------------------------------


def _extract_square_vut_symbol(image: Image.Image) -> Image.Image:
    """Crop the exact square red-and-white VUT 'T' symbol edge-to-edge (512x512)."""
    rgba = image.convert("RGBA")
    arr = np.array(rgba).astype(np.int32)
    R, G, B, A = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    red = (R > 150) & (G < 90) & (B < 90) & (A > 100)
    if not red.any():
        raise ValueError("No VUT red (#E4002B) pixels found in image.")

    h, w = red.shape
    # If the source is a wide wordmark banner (aspect > 1.3), isolate the left symbol only.
    if w / max(h, 1) > 1.3:
        red[:, int(w * 0.40) :] = False

    ys, xs = np.where(red)
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    # Enforce an exact 1:1 square bounding box around the red square
    side = max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    sx1 = max(0, cx - side // 2)
    sy1 = max(0, cy - side // 2)
    sx2 = min(w, sx1 + side)
    sy2 = min(h, sy1 + side)

    crop = rgba.crop((sx1, sy1, sx2, sy2))
    return crop.resize((LOGO_SIZE, LOGO_SIZE), Image.Resampling.LANCZOS)


def prepare_but_logo(force: bool = False) -> Path:
    """Download and crop the exact 512x512 square VUT 'T' symbol."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    if BUT_LOGO_OUT.is_file() and not force:
        print(f"Skip but_logo: {BUT_LOGO_OUT} already exists", flush=True)
        return BUT_LOGO_OUT

    errors = []
    for label, url, is_svg in [
        ("Square VUT Icon PNG", VUT_SQUARE_ICON_URL, False),
        ("Wikimedia BUT_EN.svg", VUT_SYMBOL_SVG_URL, True),
    ]:
        try:
            print(f"Fetching {label} from {url} ...", flush=True)
            raw = fetch(url)
            if is_svg:
                import cairosvg  # type: ignore

                raw = cairosvg.svg2png(bytestring=raw, output_width=2048)
            img = Image.open(io.BytesIO(raw))
            img.load()
            symbol = _extract_square_vut_symbol(img)
            symbol.save(BUT_LOGO_OUT, format="PNG")
            print(
                f"Saved clean {LOGO_SIZE}x{LOGO_SIZE} VUT symbol -> {BUT_LOGO_OUT}",
                flush=True,
            )
            return BUT_LOGO_OUT
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{label}: {exc}")
            print(f"  {label} failed: {exc}", flush=True)

    raise SystemExit(f"Could not prepare VUT logo ({'; '.join(errors)})")


# ---------------------------------------------------------------------------
# Video download
# ---------------------------------------------------------------------------


def download_videos(selected: list[str], force: bool = False) -> None:
    """Download the selected broadcast clips into ``data/input_videos/``."""
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    ytdlp = find_ytdlp()

    for name in selected:
        meta = CLIPS[name]
        output = INPUT_DIR / f"{name}.mp4"
        if output.is_file() and not force:
            print(
                f"Skip {name}: {output} already exists ({describe(output)})",
                flush=True,
            )
            continue
        if output.is_file():
            output.unlink()
        command = [
            str(ytdlp),
            "--no-playlist",
            "--no-warnings",
            "--force-overwrites",
            "-f",
            FORMAT,
            "-o",
            str(output),
            meta["url"],
        ]
        print(f"\nDownloading {name}: {meta['url']}\n  -> {output}", flush=True)
        subprocess.run(command, check=True)
        if not output.is_file():
            raise SystemExit(f"Download did not create {output}")
        print(f"Saved {name}: {describe(output)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--only",
        choices=sorted(CLIPS),
        action="append",
        help="Download only this clip (repeatable)",
    )
    parser.add_argument(
        "--only-logo",
        action="store_true",
        help="Only (re)prepare the VUT logo, skip video downloads",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download existing files"
    )
    args = parser.parse_args()

    if not args.only_logo:
        selected = args.only or list(CLIPS)
        download_videos(selected, args.force)

    logo_path = prepare_but_logo(args.force)

    print(f"\nVUT logo: {logo_path.relative_to(PROJECT_ROOT)}", flush=True)
    if not args.only_logo:
        print(f"\nBenchmark clips in {INPUT_DIR.relative_to(PROJECT_ROOT)}/:")
        for name in sorted(args.only or CLIPS):
            path = INPUT_DIR / f"{name}.mp4"
            if path.is_file():
                print(f"  {path.relative_to(PROJECT_ROOT)}  ({describe(path)})")
        print(
            "\nRender one with:\n"
            "  python pkh/overlay_video.py data/input_videos/ronaldo.mp4",
            flush=True,
        )


if __name__ == "__main__":
    main()