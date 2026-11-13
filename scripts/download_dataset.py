"""Fetch the jersey dataset: rebuild its folder under data/ and unpack the zip there.

The whole dataset is one 1.29 GB zip on Hugging Face (public: no account, no
password, no gating), so there is nothing worth keeping between runs - every run
wipes data/soccernet_closeups_998/ and downloads it again. Unpacking gives
data/soccernet_closeups_998/annotations.json plus its images/ and masks/; the
layout is described in README.md. Other datasets can live next to it in data/,
this script only touches its own folder.

Run:  python scripts/download_dataset.py
"""

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_NAME = "soccernet_closeups_998"
DATASET_DIR = PROJECT_ROOT / "data" / DATASET_NAME
ZIP_NAME = "soccernet_closeups_998.zip"
ZIP_URL = ("https://huggingface.co/datasets/MonkeyBoy999/soccernet_closeups_998"
           f"/resolve/main/{ZIP_NAME}")
ZIP_PATH = DATASET_DIR / ZIP_NAME


def download(url, dest):
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as response, dest.open("wb") as handle:
        total = int(response.headers.get("Content-Length", 0))
        done, last = 0, -1
        while chunk := response.read(1 << 20):
            handle.write(chunk)
            done += len(chunk)
            percent = 100 * done // total if total else 0
            if percent != last:
                print(f"  {percent}% ({done >> 20} MB)", end="\r")
                last = percent
    print()


def main():
    if DATASET_DIR.is_dir():
        shutil.rmtree(DATASET_DIR)  # the zip is small, so always start from scratch
    DATASET_DIR.mkdir(parents=True)

    download(ZIP_URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as archive:
        archive.extractall(DATASET_DIR)
    ZIP_PATH.unlink()  # only the unpacked files are kept

    images = len(list((DATASET_DIR / "images").glob("*.png")))
    masks = len(list((DATASET_DIR / "masks").glob("*.png")))
    print(f"{DATASET_NAME} ready in {DATASET_DIR}: {images} images, {masks} masks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
