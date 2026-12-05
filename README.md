# POVa: Chest-Logo Compositing on Football Players

Students: Samuel Ján Mucha, Samuel Kiszka

Three non-generative geometric pipelines for placing the university logo
(`data/assets/but_logo.png`) on football players in broadcast celebration
clips. All methods share the same two-argument video CLI, the same logo asset
and the shared illumination helper. Front-facing players get the red logo;
back-facing players get an in-memory FIT-blue (`#00A9E0`) variant of the same
asset.

| Method | Approach |
|---|---|
| `pkh` | YOLO-Pose keypoints + SAM 2.1 jersey masks + planar torso homography |
| `sapiens2` | YOLO-Pose crops + Sapiens2-0.4B clothing/pointmap + local chest UV mapping |
| `sam3d` | SAM 3D Body mesh reconstruction + canonical torso `(U, V)` mapping + z-buffer |

DensePose is archived under `archive/densepose_overlay/` and is not part of the
active comparison.

## Links

See [LINKS.md](LINKS.md) for the report, source repository, rendered videos,
and the 998-image dataset.

## Requirements

- Linux (the tested environment), Bash, `git`.
- Python 3.12 or newer.
- An NVIDIA GPU with CUDA for `sapiens2` and `sam3d`. `pkh` can run on CPU, but
  video rendering is much slower.
- Network access for the Python packages and model checkpoints. `HF_TOKEN` is
  optional; see below.
- About 25 GB of free disk space for the virtual environment, checkpoints, and
  datasets.

## Quick start

```bash
./install.sh
source .venv/bin/activate
```

`./install.sh` runs in a child process, so it cannot activate the environment
in your current shell. Activate it afterwards, or do both steps at once:

```bash
source install.sh
```

Sourcing is safe: the installation body runs in a subshell with `set -e`, does
not change your working directory and does not call `exit` if it fails. A
failed install returns an error without closing your interactive shell.

The installer:

- creates or reuses `.venv` (Python >= 3.12) and installs `requirements.txt`;
- clones `third_party/sam-3d-body` at a pinned commit and writes the checkpoints
  for `pkh`, `sapiens2` and `sam3d` into `models/`;
- reuses existing checkpoints and source trees, so rerunning it is safe;
- verifies the imports and prints the torch/CUDA status.

It does **not** download datasets or the benchmark clips. It also does not
install the archived DensePose runtime; that has its own
`archive/install_densepose.sh`.

The official SAM 3D Body checkpoint repository is gated on Hugging Face. The
installer first tries it and falls back to a pinned public copy of the same
commit, so a token is not required. Export `HF_TOKEN=...` before installing to
use the official repository and avoid anonymous rate limits.

## Repository layout

```text
core/                 shared paths, compositing, pose and segmentation
pkh/                  planar homography pipeline
sapiens2/             2.5D pointmap pipeline
sam3d/                3D mesh pipeline
scripts/              downloaders and evaluation helpers
  render_videos.sh    render the 5 clips with all 3 methods
  render_images.sh    render the 998 images with all 3 methods
  render_dataset_images.py  batch driver used by render_images.sh
  make_comparison_grids.py  build randomized A/B/C grids + key
notebooks/            demos and dataset preparation
archive/              archived DensePose implementation and legacy notebooks
data/                 logo, input clips and dataset (gitignored)
models/               downloaded checkpoints (gitignored)
third_party/          SAM 3D Body source (gitignored)
outputs/              rendered videos (gitignored)
install.sh            unified setup
POVa.pdf              project report
EVALUATION.md         human-evaluation protocol and scoring sheets
benchmark.py          runtime benchmark for the three pipelines
benchmark.out         raw timing log (RTX 4060 Laptop, ronaldo clip)
requirements.txt
```

## Data

The installer prepares weights only. Download the benchmark material manually
after activating `.venv`:

```bash
# Five short celebration clips plus the downloaded data/assets/but_logo.png
python scripts/download_benchmark_videos.py

# Logo only, without downloading the videos
python scripts/download_benchmark_videos.py --only-logo

# 998-frame SoccerNet close-up subset (~1.29 GB zip, ~1.4 GB unpacked)
python scripts/download_dataset.py
```

Both scripts write under `data/`, which is gitignored.
`download_benchmark_videos.py` downloads the VUT symbol, crops it to the red
square and saves a 512x512 `data/assets/but_logo.png`; existing files are
skipped unless `--force` is given. Use `--only NAME` to select individual
clips. `notebooks/logo_wrap.ipynb` only reads the finished PNG; the download
and crop live in the script. `download_dataset.py` downloads only the
998-frame segmentation set. `data/input_videos/` is what the commands below
expect.

## Usage

Each pipeline takes exactly two positional arguments: the input video and the
output MP4. Existing outputs are overwritten.

```bash
python pkh/overlay_video.py      data/input_videos/ronaldo.mp4 outputs/ronaldo_pkh.mp4
python sapiens2/overlay_video.py data/input_videos/ronaldo.mp4 outputs/ronaldo_sapiens2.mp4
python sam3d/overlay_video.py    data/input_videos/ronaldo.mp4 outputs/ronaldo_sam3d.mp4
```

Each pipeline also has an image version with the same two positional
arguments: the input image and the output image.

```bash
python pkh/overlay_image.py      data/soccernet_closeups_998/images/0000.png outputs/images/0000_pkh.png
python sapiens2/overlay_image.py data/soccernet_closeups_998/images/0000.png outputs/images/0000_sapiens2.png
python sam3d/overlay_image.py    data/soccernet_closeups_998/images/0000.png outputs/images/0000_sam3d.png
```

For the whole 998-image set, run one command:

```bash
./scripts/render_images.sh
```

It writes `outputs/images/0000_pkh.png`, `outputs/images/0000_sapiens2.png`
and `outputs/images/0000_sam3d.png` for every input image.

The logo is hardcoded to `data/assets/but_logo.png`. The red version is used for
front-facing players and an in-memory FIT-blue (`#00A9E0`) recolour for
back-facing players, selected per player and per frame. `pkh` uses a `±0.3`
dead-band (`facing_2d < -0.3` means blue), so near-profile views stay red;
`sapiens2` uses the fitted chest `side` and `sam3d` uses the mesh `facing`.
No second logo file is stored.

## Evaluation

Final video quality is evaluated qualitatively by blind human raters. See
`POVa.pdf` for the report and `EVALUATION.md` for the scoring sheet and the
vote counts.

Each clip's three renders are shown side by side (`outputs/<clip>_grid.mp4`)
with a randomized `A` / `B` / `C` order, and each rater picks the most
realistic panel. The study collected 107 valid votes: `sam3d` received 56,
`sapiens2` 35, and `pkh` 16.

```bash
# 15 renders, then the 5 randomized comparison grids
./scripts/render_videos.sh

# Rebuild only the grids from existing renders
python scripts/make_comparison_grids.py
```

`scripts/render_videos.sh` runs every clip through `pkh`, `sapiens2` and
`sam3d`, then calls `scripts/make_comparison_grids.py`. The grid script writes
the unblinding key to `outputs/grid_key.md`; keep it away from raters.

## Performance

`benchmark.py` requires CUDA and times model loading and per-frame processing
separately. Video decoding and encoding are excluded. The raw output for the
278-frame 1920x1080 `ronaldo` clip is in `benchmark.out`:

    .venv/bin/python benchmark.py data/input_videos/ronaldo.mp4

Use `--max-frames N` for a short run. `--json PATH` and `--markdown PATH` save
the table to a file.

| Method | Load (s) | Process (s) | Total (s) | ms/frame | FPS |
|---|---:|---:|---:|---:|---:|
| `pkh` | 0.48 | 74.33 | 74.80 | 267.4 | 3.74 |
| `sapiens2` | 2.54 | 805.38 | 807.92 | 2897.1 | 0.35 |
| `sam3d` | 13.85 | 858.01 | 871.86 | 3086.4 | 0.32 |

`Load` is model/asset loading, `Process` is per-frame inference and
compositing, and `Total` is their sum. Measured once on an NVIDIA RTX 4060
Laptop (8 GB). `pkh` is about 10.8x faster than `sapiens2` and 11.5x faster
than `sam3d`; `sapiens2` is only about 6% faster per frame than `sam3d`. All
three are far below the 30 FPS source rate, so they are offline rather than
real-time. Use these as a relative guide, not a production throughput
guarantee.

## Report

`POVa.pdf` is the project report. It defines the task, reviews the relevant
work, describes the three pipelines from input to painted logo, and reports the
blind side-by-side study. `EVALUATION.md` contains the raw votes and the
per-clip summary tables. The report is typeset for A4 and evaluates only `pkh`,
`sapiens2`, and `sam3d`; DensePose is archived.

## Archive

`archive/densepose_overlay/` keeps the archived DensePose implementation with
its own installer. `archive/notebooks/` keeps historical notebooks; they may
reference pre-refactor module paths.
