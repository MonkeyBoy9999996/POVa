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

## Data

`data/` is git-ignored. A future `load_data.py` will check for / download the
dataset so machines stay synchronized. Do not commit datasets or model weights.
