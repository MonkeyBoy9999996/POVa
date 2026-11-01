"""Download a YouTube clip into data/ as an OpenCV-readable MP4.

The clip is decoded frame by frame in video_segmentation.py, so only the H.264
video stream is fetched. Audio would require an ffmpeg merge, and YouTube's AV1
streams cannot be decoded by OpenCV on this machine.
"""

from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
BIN_DIR = DATA_DIR / ".bin"
URL = "https://www.youtube.com/watch?v=6rIHOdckoQw"
OUTPUT = DATA_DIR / "ronaldo.mp4"

# H.264 MP4 video only: OpenCV decodes it and no ffmpeg merge is needed.
FORMAT = "bestvideo[ext=mp4][vcodec^=avc1]/best[ext=mp4][vcodec^=avc1]/best[ext=mp4]/best"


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


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ytdlp = find_ytdlp()
    command = [
        str(ytdlp),
        "--no-playlist",
        "-f", FORMAT,
        "-o", str(OUTPUT),
        URL,
    ]
    print(f"Downloading {URL}\n  -> {OUTPUT}", flush=True)
    subprocess.run(command, check=True)
    if not OUTPUT.is_file():
        raise SystemExit(f"Download did not create {OUTPUT}")
    print(f"Saved {OUTPUT}", flush=True)
    print(
        f"Run: python video_segmentation.py {OUTPUT.relative_to(PROJECT_ROOT)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
