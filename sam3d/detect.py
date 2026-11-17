"""Stage 1: the YOLO-Pose model and the pose gate.

The notebook and ``sam3d/overlay_video.py`` gate a detection with the same three
checks.  They differ in one policy: the notebook also asks for the whole box
inside the frame, while a broadcast close-up crops the head or the feet, so the
video only requires the four torso keypoints.  That check stays with the caller;
everything else lives here, once.

Keypoints are COCO-17 in pixels.
"""

import numpy as np
from ultralytics import YOLO

from core.paths import model_path

YOLO_MODEL = "yolo26n-pose.pt"
YOLO_CONF = 0.25

# Gate thresholds, as fractions of the frame.
MIN_TORSO_CONF = 0.5
MIN_SHOULDER = 0.04
MIN_FACING_2D = 0.3

# YOLO gives COCO-17 keypoints; SAM 3D Body uses MHR-70.
COCO_SHOULDERS = (5, 6)
COCO_HIPS = (11, 12)
TORSO = COCO_SHOULDERS + COCO_HIPS


def load_yolo():
    """The pose model.  Importing this module does not load any weights."""
    return YOLO(model_path(YOLO_MODEL))


def facing_2d(shoulders, hips):
    """+1 = front, -1 = back, ~0 = profile (subject's left shoulder on image right)."""
    across = shoulders[0] - shoulders[1]
    down = hips.mean(axis=0) - shoulders.mean(axis=0)
    cross = across[0] * down[1] - across[1] * down[0]
    return float(cross / (np.linalg.norm(across) * np.linalg.norm(down) + 1e-9))


def gate(keypoints, confidence, width):
    """The checks that depend on the pose, not on where the frame ends.

    Returns the pass/fail dict plus ``facing`` and the shoulder width in pixels,
    which the notebook prints for every detection.
    """
    torso = keypoints[list(TORSO)]
    facing = facing_2d(torso[:2], torso[2:])
    left, right = keypoints[list(COCO_SHOULDERS)]
    shoulder_px = float(np.linalg.norm(left - right))
    checks = {
        "torso": float(confidence[list(TORSO)].min()) >= MIN_TORSO_CONF,
        "shoulders": shoulder_px >= MIN_SHOULDER * width,
    }
    # Comment the next line out to paint back-facing players too, as pkh does.
    # checks["front"] = facing >= MIN_FACING_2D
    return checks, facing, shoulder_px


def passes_gate(keypoints, confidence, width, height):
    """The video's gate: the torso is in frame and every pose check passes."""
    torso = keypoints[list(TORSO)]
    checks, _, _ = gate(keypoints, confidence, width)
    return bool(
        np.all(torso > 0) and np.all(torso < [width, height]) and all(checks.values())
    )


def detect(yolo, frame):
    """The boxes of the players that pass the pose gate in one frame."""
    result = yolo.predict(frame, conf=YOLO_CONF, verbose=False)[0]
    height, width = frame.shape[:2]
    found = zip(
        result.boxes.xyxy.cpu().numpy(),
        result.keypoints.xy.cpu().numpy(),
        result.keypoints.conf.cpu().numpy(),
    )
    return [box for box, xy, conf in found if passes_gate(xy, conf, width, height)]
