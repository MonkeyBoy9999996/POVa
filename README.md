# POVa: Chest-Logo Compositing on Football Players

Students: Samuel Ján Mucha, Samuel Kiszka

Three non-generative geometric approaches for placing a single university logo
(`data/assets/but_logo.png`) on the front chest of football players in broadcast
celebration clips:

| Method | Status | Approach |
|---|---|---|
| `pkh` | Implemented | YOLO-Pose keypoints + SAM 2.1 jersey masks + planar torso homography |
| `sapiens2` | Scaffold | Sapiens2-0.4B `Upper_Clothing` segmentation + dense 2.5D surface pointmap |
| `sam3d` | Scaffold | SAM 3D Body mesh reconstruction + canonical torso `(U, V)` UV mapping |

All methods use the same five clips in `data/input_videos/`, the same logo, and
the shared illumination-aware compositing in `core/compositing.py`. The
`sapiens2` and `sam3d` entrypoints parse the same two-argument CLI and exit with a
clear "not implemented yet" message.

Segmentation is evaluated on the curated SoccerNet subset using SAM 3.1-generated
reference masks. These are teacher predictions, not human-verified ground truth.
Final video quality is evaluated qualitatively by human evaluators.
See `pova_proposal.pdf` for the project scope.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Core libraries: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`,
`opencv-python`, `ultralytics`, `Pillow` (+ `jupyter`, `ipykernel` to run the notebooks).

## Model weights

All inference checkpoints (`.pt` and `.pth`) live in `models/` at the project
root. The shared `core/paths.py` helper anchors paths to its own location, so
changing working directories does not trigger another download. Existing
checkpoints are reused; missing public Ultralytics checkpoints download into
`models/`. Weights remain excluded from Git. Training checkpoints stay under
`runs/`.

```python
from core.paths import model_path
from ultralytics import YOLO, SAM

pose = YOLO(model_path("yolo26n-pose.pt"))
sam = SAM(model_path("sam2.1_t.pt"))
```

Set `YOLO_MODEL` and `SAM_MODEL` to filenames in `pkh/overlay_video.py`. For
custom weights, explicit absolute paths or project-relative paths are also
accepted. The notebooks import the same helper; start their kernels anywhere
inside the project. Manually downloaded weights such as `sam3.1_multiplex.pt`
also belong in `models/`.

## Shared code

`core/segmentation.py` is the single shared implementation for model loading,
YOLO-derived SAM2 prompts, optional person/shorts cleanup, mixed precision and
timed image inference. The SAM2 notebook and `pkh` video script import it; no
segmentation algorithm is duplicated in their cells or loops.

- `SegmentationOptions` selects the confidence threshold and cleanup passes.
- `process_image(...)` returns an `ImageSegmentation`: pose detections, jersey
  records, masks and synchronized YOLO/SAM2 timings.
- Each `JerseySegment` retains its original detection index, mask, keypoints
  and shoulder/hip `torso_points` for logo placement.

`core/compositing.py` contains the illumination-aware alpha blending shared by
all methods; `core/paths.py` resolves project, data and model paths.

Model filenames, input sizes, cleanup and precision remain editable
near the top of each script. The video defaults use 320/640 input sizes,
BF16 and person+shorts cleanup. The logo notebook retains its
640/1024 quality-oriented setup.

Run `notebooks/logo_wrap.ipynb` from top to bottom. Set `IMAGE_PATH` and optionally
`JERSEY_INDEX`; it produces `jersey_mask`, `jersey_rgba`, `selected_jersey` and
`torso_points`, then places `data/assets/but_logo.png` on the chest. The logo
keeps its original proportions on a fixed reference torso before perspective
projection. `LOGO_WIDTH_FRACTION` caps the projected width at half the shoulder
distance; `CHEST_FRACTION` controls placement and `TORSO_HEIGHT_TO_WIDTH` the
assumed reference proportions. The final RGB image is `composited_rgb`.

## Video overlay

The five benchmark clips download into `data/input_videos/`:

```bash
python scripts/download_benchmark_videos.py
python scripts/download_benchmark_videos.py --only salah --force
```

Render one clip with the implemented baseline:

```bash
python pkh/overlay_video.py data/input_videos/ronaldo.mp4 /tmp/ronaldo_pkh.mp4
```

The CLI takes exactly two positional arguments: the input video and the output
video to write. Existing outputs are overwritten. The logo is shared and
hardcoded to `data/assets/but_logo.png`. Use `--help` for the exact arguments.
Outputs are git-ignored; `outputs/` starts empty. The writer uses MPEG-4 Part 2
(`mp4v`) at source FPS and does not preserve audio.

The `sapiens2` and `sam3d` scaffolds expose the same CLI:

```bash
python sapiens2/overlay_video.py data/input_videos/ronaldo.mp4 /tmp/ronaldo_sapiens2.mp4
python sam3d/overlay_video.py data/input_videos/ronaldo.mp4 /tmp/ronaldo_sam3d.mp4
```

They currently print a not-implemented message and exit without writing an output file.

Regenerate all five `pkh` outputs with a simple loop:

```bash
    python pkh/overlay_video.py "data/input_videos/${clip}.mp4" "/tmp/${clip}_pkh.mp4"
done
```

Use the same loop with `sapiens2/overlay_video.py` or `sam3d/overlay_video.py`
once those methods are implemented.

## Quality on the bundled set

Run notebook cell 5 of `notebooks/yolo_sam2.ipynb` (500-image sweep over
YOLO × SAM2 × cleanup-combo with timing). It averages coverage and spill over
matched pairs only, so a missed jersey costs nothing and an unmatched false
positive is invisible. Ground-truth masks are model-generated, so recall is
agreement with another segmenter, not human-verified accuracy.

The SAM2 benchmark retains its 500-image, 5 YOLO x 4 SAM2 x 4 cleanup sweep.
Results are saved to `notebooks/yolo_sam_res.npy` independently of the kernel's
working directory. Older three-dimensional results must be regenerated before
plotting the cleanup comparisons. First inference may include startup overhead;
use a warmed-up run for steady-state performance comparisons.

## Data

`data/soccernet_closeups_998/` is git-ignored and reproducible from a single
public zip - no account, no password, no gating:

```bash
python scripts/download_dataset.py
```

Every run wipes `data/soccernet_closeups_998/`, downloads
`soccernet_closeups_998.zip` (1.29 GB) from `MonkeyBoy999/soccernet_closeups_998`,
unpacks it into that folder and deletes the zip again. There is no marker file
and nothing to skip, the script always rebuilds the dataset from scratch
(~1.4 GB unpacked). It uses only the standard library; every dataset gets its own
folder under `data/`, so further loaders can sit next to this one and never touch
it. `data/assets/but_logo.png` and `data/input_videos/` are produced separately
by `scripts/download_benchmark_videos.py`.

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
  assets/
    but_logo.png                 # shared 512x512 VUT logo
  input_videos/
    ronaldo.mp4
    bellingham.mp4
    bellingham_vazquez.mp4
    salah.mp4
    lewandowski.mp4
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
1-3 download and select the frames, cell 6 segments the jerseys with SAM 3.1,
and cell 8 packs the zip that is uploaded to Hugging Face.

## Archive

Legacy notebooks are kept for reference under `archive/notebooks/`:

- `jersey_overlay.ipynb` - full-jersey texture replacement demo.
- `yolo_sam.ipynb` - early SAM(1) experiment.
- `pipeline_progress.ipynb` - project progress notes.

They are historical and may still reference pre-refactor module paths.

## Known limits (do not over-claim)

- The current `pkh` logo compositor paints every segmented jersey that passes
  the mask-size check. Back-facing players are not filtered; background players,
  referees and staff can receive logos. Adding a front-facing check is a planned
  fix — 2D COCO keypoints alone cannot reliably determine facing.
- No team/role filter: the method does not know which shirt belongs to the
  celebrating player.
- No temporal smoothing or tracking: each frame is independent, so logo position
  and size can jitter between frames.
- Output is MPEG-4 Part 2 (`mp4v`), not H.264, at source FPS; there is no audio.
  Many players handle it, but it is not browser-friendly everywhere.
- Mask quality is model-dependent; YOLO/SAM2 can miss or merge jerseys in
  crowded scenes.
- The `detections` boxes are the official SoccerNet-v3 ones - players, keepers,
  referees, staff, the ball and cards - with no track identity across frames.
- `yolo_sam2.ipynb` cell 5 includes all non-ball/card detections in bbox IoU,
  so that metric is agreement with another segmenter, not human-verified player
  accuracy.

Do not commit datasets or model weights.