# POVa: Chest-Logo Compositing on Football Players

Students: Samuel Ján Mucha, Samuel Kiszka

Four non-generative geometric approaches for placing a single university logo
(`data/assets/but_logo.png`) on the front chest of football players in broadcast
celebration clips:

| Method | Status | Approach |
|---|---|---|
| `pkh` | Implemented | YOLO-Pose keypoints + SAM 2.1 jersey masks + planar torso homography |
| `sapiens2` | Implemented | YOLO-Pose crops + Sapiens2-0.4B clothing/XYZ + local chest UV mapping |
| `sam3d` | Implemented | SAM 3D Body mesh reconstruction + canonical torso `(U, V)` UV mapping |
| `densepose` | Implemented | DensePose person detection + canonical chest surface coordinates |

All methods use the same five clips in `data/input_videos/`, the same logo, and
the shared illumination calculation in `core/compositing.py`. All four methods
have working two-argument video entrypoints. `sam3d` also has a notebook demo,
see [SAM 3D Body](#sam-3d-body-sam3d).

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
`opencv-python`, `ultralytics`, `Pillow` (+ `jupyter`, `ipykernel` to run the
notebooks). Everything is installed by `pip install -r requirements.txt`;
`requirements.txt` also carries the SAM 3D Body and Sapiens2 extras, so the same command
prepares both the notebooks and the `sam3d` demo.

The GUI build of OpenCV links `libGL.so.1`, which a minimal container base image
does not ship. In this project the libraries and the display socket come from the
workshop definition rather than from pip:

- `.workshop/dev.yaml` grafts a `desktop` plug (host Wayland/X11) onto the
  `opencode` SDK and connects it to `system:desktop`;
- `.workshop/gl-libs/` is an in-project SDK whose `setup-base` hook installs
  `libgl1 libgl1-mesa-dri libegl1 libxrender1`, because the desktop interface
  proxies the socket but no GL client libraries. In-project SDKs are authored as
  `.workshop/<name>/sdk.yaml` plus `hooks/` - `sdkcraft.yaml` is only read for
  Store and `sdkcraft try` SDKs, and its build fields are ignored here.

Both take effect on `workshop refresh`. The display connection itself is not
auto-connected, so run it once after the refresh:

```bash
workshop connect dev/opencode:desktop   # or connect it from the Workshop UI
workshop connections --all              # should list desktop ... manual
```

Then `python -c "import cv2"` succeeds inside the workshop. On a desktop host
without Workshop these packages are already part of a normal Ubuntu install.

An environment that still carries the headless build from an earlier setup keeps
working, but to match `requirements.txt` exactly swap the files once:

```bash
pip install --force-reinstall opencv-python
```

OpenCV windows open through X11: if `cv2.imshow` aborts with `Could not find the
Qt platform plugin "wayland-egl"`, run it with `QT_QPA_PLATFORM=xcb`. The
notebooks do not need this, they render through matplotlib.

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

## SAM 3D Body (`sam3d`)

`sam3d` reconstructs one MHR mesh per player with
`facebook/sam-3d-body-dinov3` (18 439 vertices, 36 874 triangles), derives a
canonical chest `(U, V)` frame from the mesh's own shoulder/hip keypoints and
paints the logo through a per-pixel UV map, depth-tested against a full-body
z-buffer. The demo is `notebooks/sam3d_chest_demo.ipynb`; the video entrypoint
`sam3d/overlay_video.py` runs the same stages on every frame.

One command installs everything:

```bash
./install_sam3d.sh
```

It always installs from scratch: it deletes `third_party/sam-3d-body` and
`models/sam-3d-body-dinov3/` if they exist, then recreates them by cloning the
repo and downloading the checkpoints (~2.9 GB), so a half-finished run never
leaves a broken tree behind. Python packages (torch via `ultralytics`, plus the
SAM 3D Body extras listed in `requirements.txt`) are installed into the project
`.venv`, which is created if missing. The download is the slow part (1.5 minutes on a fast link, up to 45 minutes when
Hugging Face throttles anonymous requests); `export HF_TOKEN=...` beforehand lifts
that limit, no access request needed.

Three details the script handles that a plain `pip install` cannot:

- the cloned repo ships no `setup.py`/`pyproject.toml`, so it is imported by
  putting `third_party/sam-3d-body` first on `sys.path` (the notebook does this in
  its first cell, ahead of the stray `sam_3d_body` copy that can end up in
  `site-packages`);
- `detectron2` only appears in the training tools under `tools/`, so the
  inference path needs nothing beyond the extras in `requirements.txt` (no MoGe,
  SAM3 or pyrender either);
- `facebook/sam-3d-body-dinov3` is gated: its files download only after you
  request access on Hugging Face and export a token with that access, otherwise
  the request returns `401`. The installer therefore tries the official repo
  first and, when that is refused, downloads `jetjodh/sam-3d-body-dinov3` - a
  public copy of the same commit `1f026b2`, pinned by revision so the config and
  weights cannot drift. Both routes end with the same three files
  (`model.ckpt`, `assets/mhr_model.pt`, `model_config.yaml`), which
  `load_sam_3d_body("models/sam-3d-body-dinov3/model.ckpt", ...)` then reads
  locally without touching the network again.

Run the demo (needs a CUDA device, the estimator hard-codes `.to("cuda")`, and
about 3.5 GB of VRAM):

```bash
python -m nbconvert --to notebook --execute --inplace notebooks/sam3d_chest_demo.ipynb
```

It finishes in about 45 s and writes `outputs/sam3d_chest_0836.png`. The chest
UV table is built in memory by Stage 3 and reused directly by Stage 4. Stage 1
shows the YOLO-Pose detections and the pose gate, Stage 2 the MHR
surfaces as flat silhouettes with a wireframe torso crop, Stage 3 the UV table
in `(U, V)` space with the grid warped onto the jersey, Stage 4 the final overlay
with chest crops, shaded by the frame's brightness and bent by its folds. The
notebook has no closing notes cell; the limits are in
[Known limits](#known-limits-do-not-over-claim).

## Sapiens2 (`sapiens2`)

The Sapiens2 pipeline uses YOLO-Pose to locate players and Sapiens2-0.4B to
identify their clothing and estimate a 3D pointmap. Shoulder and hip keypoints
position a torso template, which defines the logo's size and placement on the
chest. The pointmap adds local surface detail, while the clothing mask and
image brightness control where the logo is drawn and how it is shaded.

Install the dependencies and model checkpoints with Python 3.12 or newer:

```bash
./install_sapiens2.sh
```

The installer uses the project `.venv` and stores the Sapiens2 checkpoints in
`models/sapiens2/`. To overlay the project logo on a video, run:

```bash
.venv/bin/python sapiens2/overlay_video.py data/input_videos/ronaldo.mp4 outputs/ronaldo_sapiens2.mp4
```

Inference requires an NVIDIA GPU with CUDA. Both models stay on the GPU when
memory allows; otherwise, inactive models are moved to CPU automatically.
The script processes every frame and saves an MP4 at the source frame rate,
without audio.

## DensePose (`archive/densepose_overlay`)

DensePose detects players and maps their visible pixels to a canonical body
surface. The logo occupies a fixed region of the front-torso chart and is
blended using the frame's brightness. Detection and mapping use DensePose alone.

Install on Linux or WSL with a C++ compiler (`g++`) available:

```bash
./archive/install_densepose.sh
.venv/bin/python archive/densepose_overlay/overlay_video.py data/input_videos/ronaldo.mp4 outputs/ronaldo_densepose.mp4
```

The installer builds a pinned Detectron2 revision in the project `.venv` and
downloads the official R50-FPN checkpoint to `models/densepose/`. Inference
requires CUDA. Chest placement is configured near the top of
`archive/densepose_overlay/chest.py`. Each frame is processed independently; output
keeps the source frame rate, without audio. Ctrl+C saves the completed frames.
The mapping follows the body surface; loose fabric and uncertain UV predictions
can still cause distortion or jitter.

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

`core/compositing.py` contains the shared illumination calculation and UV texture
blending, plus `fit_blue_logo`, which recolours the red BUT logo to FIT blue
(`#00A9E0`) in memory for back-facing players. `core/pose.py` holds the shared
2D facing helper. `core/paths.py` resolves project, data and model paths.
`core/log.py` provides timestamped console messages.

`sam3d` splits its stages the same way: `sam3d/chest.py` is the only geometry and
painting code, `sam3d/detect.py` the only YOLO-Pose load and pose gate,
and `sam3d/mesh.py` the only SAM 3D Body load and mesh record. The notebook and
`sam3d/overlay_video.py` import those modules, so neither carries a second
implementation. The gate differs in one deliberate place: the notebook asks for
the whole box inside the frame, the video only for the four torso keypoints.
The facing check is the marked last line of `gate`: commenting it out makes both
callers accept back-facing players, like `pkh`, which has no facing test at all.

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
python pkh/overlay_video.py data/input_videos/ronaldo.mp4 outputs/ronaldo_pkh.mp4
```

The CLI takes exactly two positional arguments: the input video and the output
video to write. Existing outputs are overwritten. The logo is shared and
hardcoded to `data/assets/but_logo.png`: front-facing players get the red
version, back-facing players get an in-memory FIT-blue (`#00A9E0`) recolour, so
no second asset file is needed. Use `--help` for the exact arguments.
Outputs are git-ignored; `outputs/` starts empty. The writer uses MPEG-4 Part 2
(`mp4v`) at source FPS and does not preserve audio.

Run the mesh method on a clip:

```bash
python sam3d/overlay_video.py data/input_videos/bellingham_vazquez.mp4 outputs/bellingham_sam3d.mp4
```

It runs YOLO-Pose, keeps the torsos in view, reconstructs one MHR mesh per kept
player and paints the logo through the chest UV table of the largest player of
each facing, in memory, exactly like the notebook - once per frame. Each frame is
independent, so the logo follows the body but can jitter slightly; there is no
tracking. The detection gate is the notebook's, except that only the four torso
keypoints have to be inside the frame: a broadcast close-up crops the head or the
feet, and the notebook's whole-box rule would drop the subject in those frames.
With the facing line in `sam3d/detect.py` commented out, back-facing players are
accepted as well and the FIT-blue logo is painted on the back, mirrored so it
still reads left to right; side-on players (`|facing| < 0.3`) are skipped,
because their side would flip from frame to frame. The output uses the same
writer as `pkh` (MPEG-4 Part 2, source FPS, no audio).

Run the dense-surface method with the same input/output CLI:

```bash
python sapiens2/overlay_video.py data/input_videos/ronaldo.mp4 outputs/ronaldo_sapiens2.mp4
```

The same two positional arguments are used by all four methods. Ctrl+C saves
the completed frames.

Regenerate all five `pkh` outputs with a simple loop:

```bash
    python pkh/overlay_video.py "data/input_videos/${clip}.mp4" "outputs/${clip}_pkh.mp4"
done
```

Use the same loop with `sam3d/overlay_video.py` for the mesh method.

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
  the mask-size check. There is no facing test: a back view gets the FIT-blue
  logo on the back, and background players, referees and staff can receive
  logos too. The colour switch has a ±0.3 dead-band: only clearly back-facing
  players (`facing_2d < -0.3`) get blue, so near-profile views stay red.
  `sam3d` gates on the 2D keypoint cross product (commenting one line turns that
  off), reads the side from the mesh and picks the matching table.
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
- `sam3d` processes every frame independently: the mesh is re-estimated from
  scratch, so the logo follows the body but can jitter, and a frame where the
  gate drops the player loses the logo for that frame. Occlusion is only as good
  as the monocular mesh: when the predicted arm sits behind the chest (the
  defender's forearm in the demo frame, a celebration mid-turn in the video) the
  logo is painted over the sleeve, and if the whole mesh is off the body it can
  float past the silhouette for a frame or two - the z-buffer clips to the mesh,
  not to the image. The patch is flat in the chest tangent plane and the chest
  frame is geometric, not fitted to the printed jersey artwork. Like `pkh`, it
  paints every player whose torso survives the gate, crowd included; with the
  facing check commented out that includes back views, painted on the back.

Do not commit datasets or model weights.
