# POVa: Automatic Soccer Jersey Segmentation and Texture Replacement

Students: Samuel Ján Mucha, Samuel Kiszka

Automated pipeline to isolate player jerseys in broadcast soccer footage and
composite custom designs / sponsor logos onto them. Scope: close-up shots and
player celebration sequences.

Pipeline: YOLOv8-Pose detection -> HSV K-Means player filtering ->
SAM / SAM2 keypoint-prompted segmentation -> OpenCV perspective warp compositing.

Evaluation: SAM on Kaggle Football Player Segmentation (ground-truth masks),
demo on SoccerNet video (no segmentation labels). Simple perspective warp only,
no photorealistic relighting. See `notebooks/pipeline_progress.ipynb` and
`pova_proposal.pdf`.

## Setup (Python 3.14)

```bash
python3.14 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Core libraries: `numpy`, `pandas`, `matplotlib`, `scikit-learn`,
`opencv-python`, `ultralytics` (+ `jupyter`, `ipykernel` to run the notebook).

## Data (Phase 1)

`data/` is git-ignored. Fetch the tracking set (public, no Hugging Face
account or NDA needed):

```bash
python load_data.py
```

### What gets downloaded (verify before running)

- Source: `SoccerNet/SN-Tracking-2023` `train.zip`, ~9.6 GB transfer
  (deleted after unpack).
- Kept locally: the 50 clips with the largest median player-box
  height, each as `data/tracking/<CLIP>/` with `img1/*.jpg` + `gt.txt` +
  `det.txt` + `seqinfo.ini`. Jersey-style thumbnails will later be cropped
  from these frames; curation and cropping scripts come later.

### Clip data format (`data/tracking/<CLIP>/`)

Each clip is a 30 s broadcast view (25 fps, 1920x1080), stored MOT-style:

```text
<CLIP>/
  img1/000001.jpg ... img1/000750.jpg  # frames, 1-based, zero-padded
  gt/gt.txt        # ground-truth boxes (see below)
  det/det.txt      # baseline detections in the same format
  seqinfo.ini      # name, frameRate=25, seqLength, imWidth/Height, imExt
  gameinfo.ini     # game metadata (date/teams), not used by the pipeline
```

`gt.txt` — one row per visible object per frame, 10 comma-separated values:

```text
frame, id, x, y, w, h, conf, -1, -1, -1
1,1,914,855,55,172,1,-1,-1,-1
```

- `frame`: 1-based frame number, matches `img1/%06d.jpg`.
- `id`: person/track identity, persistent across frames.
- `x, y, w, h`: box top-left corner + width/height **in pixels**
  (origin top-left). NOT normalized, NOT xyxy. Convert for YOLO-style
  comparison: `cx = (x + w/2)/1920`, `cy = (y + h/2)/1080`,
  `bw = w/1920`, `bh = h/1080`.
- `conf`: always 1 for ground truth.
- Last three columns are unused `-1` placeholders (MOT20 compatibility).
- No class column: rows mix players, goalkeepers, referees, and the ball.

`det.txt` — same 10 columns, but model-produced baseline detections:
`conf` is the detector score (threshold it, e.g. >= 0.5) and `id` carries
no identity — never use it for track consistency, only `gt.txt` ids.

### Sync contract

- If `data/tracking/` already holds clips, the script does nothing.
  Otherwise it wipes `data/` and redownloads from scratch.
- `manifests/tracking.txt` lists the kept clips with their median
  box-height fractions.

### Known annotation limits (do not over-claim)

- Tracking: GT boxes only (`frame, track, x, y, w, h, conf=1`, MOT20-style;
  players/refs/ball, no kit labels). No keypoints or masks.
- Pose GT and segmentation masks do not exist in Phase 1 data: pose runs
  are qualitative until a hand-annotated subset (bbox + keypoints + jersey
  polygon, cropped from these clips) exists.

Do not commit datasets or model weights.
