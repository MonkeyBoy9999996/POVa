# POVa: Automatic Soccer Jersey Segmentation and Texture Replacement

Students: Samuel Ján Mucha, Samuel Kiszka

Automated pipeline to isolate player jerseys in broadcast soccer footage and
composite custom designs / sponsor logos onto them. Scope: close-up shots and
player celebration sequences.

Current pipeline: pretrained YOLO-Pose -> keypoint-prompted SAM2 jersey masks.
`video_segmentation.py` previews or saves masks for every video frame.
`notebooks/logo_wrap.ipynb` places a logo on a still-image jersey using torso-based
perspective projection, alpha clipping and blending. Tracking and temporally
stable logo placement in video remain future work.

Segmentation is evaluated on the curated SoccerNet subset using SAM 3.1-generated
reference masks. These are teacher predictions, not human-verified ground truth.
See `pova_proposal.pdf` for the project scope.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Core libraries: `numpy`, `pandas`, `matplotlib`, `scikit-learn`,
`opencv-python`, `ultralytics` (+ `jupyter`, `ipykernel` to run the notebook).

## Model weights

All inference checkpoints (`.pt` and `.pth`) live in `models/` at the project root.
The shared `model_paths.py` helper anchors paths to its own location, so changing
working directories does not trigger another download. Existing checkpoints are
reused; missing public Ultralytics checkpoints download into `models/`.
Weights remain excluded from Git. Training checkpoints stay under `runs/`.

```python
from model_paths import model_path
from ultralytics import YOLO, SAM

pose = YOLO(model_path("yolo26n-pose.pt"))
sam = SAM(model_path("sam2.1_t.pt"))
```

Set `YOLO_MODEL` and `SAM_MODEL` to filenames in `video_segmentation.py`.
For custom weights, explicit absolute paths or project-relative paths are also
accepted. The notebooks import the same helper; start their kernels anywhere
inside the project. Manually downloaded weights such as `sam3.1_multiplex.pt`
also belong in `models/`.

## Measured performance

Measured gpus described in the table below, Ultralytics 8.4.174, torch 2.14.1+cu130,
with the `video_segmentation.py` defaults (YOLO-pose @320, SAM2.1-t @640, BF16,
`torch.compile` enabled), warm models, clips decoded from MP4:

GPUs:
| id   | model              | mem  |
|------|--------------------|------|
| gpu1 | RTX 4060 Laptop    | 8 GB |
| gpu2 | RTX 3050 Ti Laptop | 4 GB |

Results:
| GPU  | Source    | YOLO   | SAM2 + masks | Pipeline | Total incl. decode + overlay |
|------|-------    | ---    | ---          | ---      | ---     |
| gpu1 | 1280x720  | ~10 ms | ~18 ms       | ~36 FPS  | ~33 FPS |
| gpu1 | 1920x1080 | ~10 ms | ~25 ms       | ~29 FPS  | ~26 FPS |
| gpu2 | 1920x1080 | ~28 ms | ~74 ms       | ~9.7 FPS | ~6.4 FPS |

Reproduce with `python video_segmentation.py clip.mp4 --no-display --max-frames 40`.
`--output` adds MP4 encoding, roughly 12 ms per 720p frame and 25 ms per 1080p
frame with `mp4v`, so saving a 1080p video is not realtime.

For reference, the notebook settings (YOLO @320, SAM2 @640, BF16, `sam2.1_t`,
two optional cleanup passes) take ~137 ms per 720p frame on the same laptop,
about 7 FPS. The earlier notebook benchmark reported 344-1277 ms per image on an
RTX 3050 Ti, which matches that slower path, not the video script.

`torch.compile` is on by default and requires a working PyTorch/Triton compiler
toolchain. If unavailable, set `COMPILE_YOLO=False` and
`COMPILE_SAM_ENCODER=False` in the video script. Loading and warmup are excluded
from reported FPS. Saved videos use the source FPS even when rendering is slower;
the OpenCV writer does not preserve audio.

## Quality on the bundled set

Run notebook cell 5 of `notebooks/yolo_sam2.ipynb` (500-image sweep over
YOLO × SAM2 × cleanup-combo with timing). It averages coverage and spill over
matched pairs only, so a missed jersey costs nothing and an unmatched false
positive is invisible. Ground-truth masks are model-generated, so recall is
agreement with another segmenter, not human-verified accuracy.

## Shared segmentation and logo notebook

`utils/segment_jerseys.py` is the single shared implementation for model loading,
YOLO-derived SAM2 prompts, optional person/shorts cleanup, mixed precision and
timed image inference. The SAM2 notebook, video script and logo notebook import
it; no segmentation algorithm is duplicated in their cells or loops.

- `SegmentationOptions` selects the confidence threshold and cleanup passes.
- `process_image(...)` returns an `ImageSegmentation`: pose detections, jersey
  records, masks and synchronized YOLO/SAM2 timings.
- Each `JerseySegment` retains its original detection index, mask, bounding box,
  keypoints, confidences and shoulder/hip `torso_points` for logo placement.

Model filenames, input sizes, cleanup, precision and compilation remain editable
near the top of each notebook/script. The video defaults use 320/640 input sizes,
BF16 and direct masks. The SAM2 demo/benchmark uses 320/640 with its configured
cleanup flags; the logo notebook retains its 640/1024 quality-oriented setup.

Run `notebooks/logo_wrap.ipynb` from top to bottom. Set `IMAGE_PATH` and optionally
`JERSEY_INDEX`; it produces `jersey_mask`, `jersey_rgba`, `selected_jersey` and
`torso_points`, then places `data/but_logo.png` on the chest. The logo keeps its
original proportions on a fixed reference torso before perspective projection.
`LOGO_WIDTH_FRACTION` caps the projected width at half the shoulder distance;
`CHEST_FRACTION` controls placement and `TORSO_HEIGHT_TO_WIDTH` the assumed
reference proportions. The final RGB image is `composited_rgb`.

CPU-only regression checks (no model downloads):

```bash
python -m unittest discover -s tests -v
```

Video examples:

```bash
python video_segmentation.py data/videos/video.webm --no-display --max-frames 30
python video_segmentation.py data/videos/video.webm --no-display --output data/videos/video_masked.mp4
```

The SAM2 benchmark retains its 500-image, 5 YOLO x 4 SAM2 x 4 cleanup sweep.
Results are saved to `notebooks/yolo_sam_res.npy` independently of the kernel's
working directory. Older three-dimensional results must be regenerated before
plotting the cleanup comparisons. First inference may include startup overhead;
use a warmed-up run for steady-state performance comparisons.

## Video overlay

Three short 1080p clips used for the overlay benchmarks download into `data/`:

```bash
python download_benchmark_videos.py                  # ronaldo, messi, mbappe
python download_benchmark_videos.py --only messi --force
```

`download_textures.py` crops six realistic jersey textures out of CC-licensed
photographs of real shirts on Wikimedia Commons into
`assets/textures/jerseys/` and draws the demo crest
`assets/textures/logos/pova_fc.png`. Sources and licenses are listed in
`assets/textures/SOURCES.md`.

Render one clip:

```bash
# Replace the whole shirt with a texture
python overlay_video.py data/ronaldo.mp4 --mode jersey \
    --texture assets/textures/jerseys/green_sash.png --output jersey.mp4

# Project a logo onto the chest
python overlay_video.py data/ronaldo.mp4 --mode logo \
    --texture assets/textures/logos/pova_fc.png --output logo.mp4
```

Use `--no-display` for headless runs and `--max-frames N` for a quick check.
`--no-cleanup` disables the person-mask and shorts SAM2 passes when speed
matters more than mask precision; `--alpha` controls the blend. The shared
torso geometry and compositing live in `utils/overlay.py`. Close-ups whose hips
fall outside the frame still segment from the upper body.

## Data

`data/` is git-ignored and reproducible from a single public zip - no account,
no password, no gating:

```bash
python load_data.py
```

Every run wipes `data/soccernet_closeups_998/`, downloads
`soccernet_closeups_998.zip` (1.29 GB) from `MonkeyBoy999/soccernet_closeups_998`,
unpacks it into that folder and deletes the zip again. There is no marker file
and nothing to skip, the script always rebuilds the dataset from scratch
(~1.4 GB unpacked). It uses only the standard library; every dataset gets its own
folder under `data/`, so further loaders can sit next to this one and never touch
it.

### What the dataset is

998 close-up replay frames with their jerseys segmented, cut from the open
`Voxel51/SoccerNet-V3` export (the official SoccerNet-v3 frames together with
its annotations). Frames were selected with three rules:

1. the camera angle is a replay (`group` starts with `replay`),
2. the largest player box is at least 40% of the frame height,
3. that box does not touch the frame border (margin 0.02).

That gives exactly 998 frames out of 55 matches and 6 leagues
(`england_epl`, `spain_laliga`, `italy_serie-a`, `germany_bundesliga`,
`france_ligue-1`, `europe_uefa-champions-league`), seasons 2014/15 - 2016/17.
The frames are PNGs, 728 at 1280x720 and 270 at 1920x1080. The sizes are mixed,
so every record carries its own `width`/`height`.

### What is in `data/`

```text
data/
  soccernet_closeups_998/
    annotations.json             # {"images": [ ...998 records... ]}, 29 MB
    images/0000.png ... 0997.png # the frames
    masks/0000.png  ... 0997.png # the jersey mask of each frame
```

One record per frame in `annotations.json`:

- `id` - `"0000"` ... `"0997"`; the same number is used in `images/` and `masks/`.
- `file` - path of the frame inside `data/soccernet_closeups_998/`, i.e.
  `images/<id>.png`.
- `width`, `height` - the frame size in pixels (one of the two sizes above).
- `source`, `group`, `match`, `league`, `year`, `score` - straight from
  SoccerNet-v3: the original export path, the camera angle (`replay_1`, ...),
  `2015-04-11 - 19-30 Burnley 0 - 1 Arsenal`, the league, the season and the
  scoreline at that moment.
- `detections` - the SoccerNet-v3 boxes of the frame (5442 in total, 1-19 per
  frame). Each one is `{"label", "jersey_number", "bbox_norm", "bbox_px"}`:
  - `label` - `Player team left` / `Player team right`,
    `Goalkeeper team left` / `Goalkeeper team right`, `Main referee`,
    `Side referee`, `Staff members`, `Ball`, `Red card`, `Wall of players`.
  - `jersey_number` - the shirt number, `-1.0` when it cannot be read.
  - both boxes use the YOLO convention `[x_center, y_center, width, height]`:
    `bbox_norm` as a fraction of the frame, `bbox_px` in pixels of that frame.
- `jersey_segmentation` - the jersey masks of the frame, see below.

### Jersey masks (`jersey_segmentation`)

```json
{"prompt": "jersey", "conf": 0.5, "mask": "masks/0000.png",
 "segments": [{"score": 0.95, "bbox": [308.5, 372.8, 497.8, 528.0],
               "points": [490.0, 372.0, 489.0, 373.0, "..."]}]}
```

- `segments[k]` is one jersey: `score` is the model confidence, `bbox` its box in
  pixels `[x1, y1, x2, y2]` and `points` the flat outline in pixels
  (`[x1, y1, x2, y2, ...]`, exactly what `result.masks.xy` returns).
- `masks/<id>.png` is the same information as an 8-bit indexed raster: `0` is
  background and `k` is the k-th entry of `segments`. **This raster is the mask to
  composite through** - it keeps every blob of a jersey (a shirt split in two by
  an arm stays two regions), while `points` is the outline with thin bridges
  between the blobs.
- The masks were produced by SAM 3.1 (`sam3.1_multiplex.pt`, the weights are not
  in the repo) with the text prompt `"jersey"`, confidence 0.5 and NMS IoU 0.7:
  one call per frame segments every jersey at once, no boxes or points needed.
  That yields 4533 jerseys (1-15 per frame, 4.5 on average), shirt only - no head,
  shorts, socks or boots - for standing and sliding players alike.
- Cleaning applied while writing them: a mask smaller than 32 px is dropped as
  speckle, and a mask already covered more than half by a better scoring one is
  dropped, so every jersey appears exactly once. Where two masks overlap, the
  better scoring one keeps the pixels.

`notebooks/prepare_dataset.ipynb` is the notebook that builds all of this: cells
1-3 download and select the frames, cell 5 segments the jerseys, cell 7 packs the
zip that is uploaded to Hugging Face.

### Known limits (do not over-claim)

- The masks are model-generated (a teacher for knowledge distillation), not
  hand-checked; at confidence 0.5 a crowded wide replay can still pick up a
  background shirt.
- Jerseys only: no keypoints, no pose labels, no shorts/socks, no kit colours.
- The `detections` boxes are the official SoccerNet-v3 ones - players, keepers,
  referees, staff, the ball and cards - with no track identity across frames.

Do not commit datasets or model weights.
