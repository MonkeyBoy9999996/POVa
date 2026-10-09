"""Phase 1 data loader: download the SoccerNet tracking set, keep the best clips.

Source (public, no Hugging Face account / NDA needed):
  SN-Tracking-2023/train.zip (~9.6 GB): 30 s clips with GT box CSVs.

Kept locally (~8 GB):
  data/tracking/<CLIP>/  (img1/*.jpg + gt.txt + det.txt + seqinfo.ini)
  for the 50 clips with the largest median player-box height.

Logic: if data/tracking/ already holds clips, do nothing.
Otherwise wipe data/ and redownload from scratch.

Run:  python load_data.py
"""

import csv
import os
import shutil
import sys
import urllib.request
import zipfile

TRACK_URL = "https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/resolve/main/train.zip"

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

N_CLIPS = 50


def has_clips(folder):
    for entry in os.listdir(folder):
        if os.path.isdir(os.path.join(folder, entry)):
            return True
    return False


def download(url, dest):
    print(f"downloading {url}")
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        done, last = 0, -1
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            pct = int(100 * done / total) if total else 0
            if pct != last:
                print(f"  {pct}% ({done >> 20} MB)", end="\r")
                last = pct
    print()


def box_median_frac(gt_text, im_h):
    by_frame = {}
    for row in csv.reader(gt_text.splitlines()):
        if len(row) < 6:
            continue
        try:
            by_frame.setdefault(int(float(row[0])), []).append(float(row[5]) / im_h)
        except ValueError:
            pass
    medians = sorted(sum(v) / len(v) for v in by_frame.values() if v)
    return medians[len(medians) // 2] if medians else 0.0


def im_height_from_seqinfo(text):
    for line in text.splitlines():
        if line.startswith("imHeight"):
            return float(line.split("=", 1)[1])
    return 1080.0


def main():
    data = DATA_DIR
    tracking_dir = os.path.join(data, "tracking")

    if os.path.isdir(tracking_dir) and has_clips(tracking_dir):
        print("tracking clips already present, nothing to do")
        return 0

    # Fresh start: prune everything.
    if os.path.isdir(data):
        shutil.rmtree(data)
    os.makedirs(os.path.join(data, "manifests"))

    tmp = os.path.join(data, "_tmp")
    os.makedirs(tmp)

    tzip = os.path.join(tmp, "tracking_train.zip")
    download(TRACK_URL, tzip)
    with zipfile.ZipFile(tzip) as zf:
        names = zf.namelist()
        clips = sorted({n.split("/")[1] for n in names
                        if n.startswith("train/") and len(n.split("/")) > 2})
        scores = {}
        for clip in clips:
            gt_name, seq_name = f"train/{clip}/gt/gt.txt", f"train/{clip}/seqinfo.ini"
            if gt_name not in names or seq_name not in names:
                continue
            gt_text = zf.read(gt_name).decode("utf-8", "replace")
            im_h = im_height_from_seqinfo(zf.read(seq_name).decode("utf-8", "replace"))
            scores[clip] = box_median_frac(gt_text, im_h)
        keep = sorted(scores, key=lambda c: (-scores[c], c))[:N_CLIPS]
        print(f"keeping {len(keep)} of {len(scores)} clips (best first):")
        for clip in keep:
            print(f"  {clip} (median box height {scores[clip]:.3f} of frame)")
        os.makedirs(os.path.join(data, "tracking_tmp"))
        for clip in keep:
            for n in [m for m in names if m.startswith(f"train/{clip}/")]:
                zf.extract(n, os.path.join(data, "tracking_tmp"))
        os.makedirs(tracking_dir, exist_ok=True)
        for clip in keep:
            os.rename(os.path.join(data, "tracking_tmp", "train", clip),
                      os.path.join(tracking_dir, clip))
        shutil.rmtree(os.path.join(data, "tracking_tmp"))
    os.remove(tzip)
    shutil.rmtree(tmp)

    with open(os.path.join(data, "manifests", "tracking.txt"), "w") as f:
        for clip in keep:
            f.write(f"{clip} {scores[clip]:.4f}\n")
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
