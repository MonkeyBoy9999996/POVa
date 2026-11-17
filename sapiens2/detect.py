"""Stage 1: accepted YOLO-Pose detections and padded player crops."""

import numpy as np

from sam3d.detect import YOLO_CONF, YOLO_MODEL, load_yolo, passes_gate
from sapiens2.inference import DEVICE

YOLO_IMGSZ = 640
CROP_PADDING = 0.1


def detect(yolo, frame):
    result = yolo.predict(
        frame, conf=YOLO_CONF, imgsz=YOLO_IMGSZ, device=DEVICE, verbose=False, save=False
    )[0]
    if result.keypoints is None or result.keypoints.conf is None:
        return []
    height, width = frame.shape[:2]
    records = zip(
        result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(),
        result.keypoints.xy.cpu().numpy(), result.keypoints.conf.cpu().numpy(),
    )
    people = []
    for box, score, points, confidence in records:
        if not np.isfinite(points).all() or not np.isfinite(confidence).all():
            continue
        if not passes_gate(points, confidence, width, height):
            continue
        if not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
            continue
        pad = (box[2:] - box[:2]) * CROP_PADDING
        low = np.maximum(np.floor(box[:2] - pad), [0, 0]).astype(int)
        high = np.minimum(np.ceil(box[2:] + pad), [width, height]).astype(int)
        if np.any(high <= low):
            continue
        people.append({
            "box": (*low, *high), "score": float(score),
            "keypoints": points - low.astype(np.float32),
        })
    return people
