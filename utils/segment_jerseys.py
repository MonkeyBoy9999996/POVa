"""Shared jersey segmentation — exact copy of the notebook implementation.

This is the tested precision ground truth from
``notebooks/yolo_sam2.ipynb`` cell 3. Both the notebook and
``video_segmentation.py`` import from here; neither modifies the algorithm.

Performance notes: masks stay on the GPU as a single bool tensor
``[N, H, W]`` through the optional cleanup passes and are converted to a
list of numpy arrays only once at the end (one batched device-to-host
transfer instead of one per mask).
"""

from __future__ import annotations

import torch
from ultralytics import SAM
from ultralytics.engine.results import Results


@torch.inference_mode()
def segment_jerseys(
    image,
    pose_result: Results,
    sam_model: SAM,
    use_person_mask: bool = False,
    substract_shorts: bool = False,
):
    SHOULDERS = [5, 6]
    HIPS = [11, 12]
    KNEES = [13, 14]
    WRISTS = [9, 10]
    NOSE = [0]
    ELBOWS = [7, 8]
    SLEEVES_TORSO = SHOULDERS + ELBOWS + HIPS

    sam_model.predictor.reset_image()
    sam_model.predictor.set_image(image)

    h, w = image.shape[:2]

    all_bboxes, all_points, all_labels = [], [], []
    kept, kept_pts, kept_conf = [], [], []

    # Direct jersey segmentation
    for row, (points, confidence) in enumerate(
        zip(
            pose_result.keypoints.xy.cpu().numpy(),
            pose_result.keypoints.conf.cpu().numpy(),
        )
    ):
        if confidence[SLEEVES_TORSO].min() < 0.5:  # skip low confidence poses
            continue

        torso_pts = points[SLEEVES_TORSO]
        tx1, ty1 = torso_pts.min(axis=0)
        tx2, ty2 = torso_pts.max(axis=0)
        w_pad = 0.15 * (tx2 - tx1)
        torso_box = [
            max(0, tx1 - w_pad),
            max(0, ty1 - 0.05 * (ty2 - ty1)),
            min(w, tx2 + w_pad),
            min(h, ty2),
        ]

        left_shoulder, right_shoulder = points[SHOULDERS]
        left_hip, right_hip = points[HIPS]
        left_mid = left_hip * 0.8 + left_shoulder * 0.2
        right_mid = right_hip * 0.8 + right_shoulder * 0.2

        pos_pts = [
            left_shoulder.tolist(),
            right_shoulder.tolist(),
            left_mid.tolist(),
            right_mid.tolist(),
        ]
        neg_pts = points[WRISTS + NOSE + KNEES].tolist()

        all_bboxes.append(torso_box)
        all_points.append(pos_pts + neg_pts)
        all_labels.append([1] * len(pos_pts) + [0] * len(neg_pts))
        kept.append(row)
        kept_pts.append(points)
        kept_conf.append(confidence)

    if not all_bboxes:
        return []

    result = sam_model.predictor(
        image, bboxes=all_bboxes, points=all_points, labels=all_labels
    )[0]
    if result.masks is None:
        return []

    # Keep masks on GPU as a single bool tensor [N, H, W].
    jerseys = result.masks.data.bool()
    n = jerseys.shape[0]
    aligned = n == len(kept)

    # Optional: intersect jerseys with predicted person silhouettes.
    if aligned and use_person_mask and pose_result.boxes is not None:
        person_boxes = pose_result.boxes.xyxy.cpu().numpy()[kept]
        person = sam_model.predictor(image, bboxes=person_boxes)[0]
        if person.masks is not None and len(person.masks.data) == n:
            jerseys &= person.masks.data.bool()

    # Optional: remove lower-body spill near the waistband.
    if aligned and substract_shorts:
        shorts_boxes, shorts_points, shorts_rows = [], [], []
        for row in range(n):
            points = kept_pts[row]
            confidence = kept_conf[row]
            if confidence[KNEES].min() < 0.5:
                continue
            hips, knees = points[HIPS], points[KNEES]
            torso_h = hips[:, 1].max() - points[SHOULDERS][:, 1].min()
            x1 = min(hips[:, 0].min(), knees[:, 0].min())
            x2 = max(hips[:, 0].max(), knees[:, 0].max())
            pad = 0.35 * (x2 - x1)
            y1 = hips[:, 1].max()
            y2 = max(knees[:, 1].max(), y1 + 0.45 * torso_h)
            shorts_boxes.append([max(0, x1 - pad), y1, min(w, x2 + pad), min(h, y2)])
            shorts_points.append(
                [
                    (hip + f * (knee - hip)).tolist()
                    for f in (0.2, 0.8)
                    for hip, knee in zip(hips, knees)
                ]
            )
            shorts_rows.append(row)

        if shorts_boxes:
            shorts = sam_model.predictor(
                image,
                bboxes=shorts_boxes,
                points=shorts_points,
                labels=[[1, 1, 1, 1]] * len(shorts_boxes),
            )[0]
            if shorts.masks is not None and len(shorts.masks.data) == len(shorts_boxes):
                jerseys[shorts_rows] &= ~shorts.masks.data.bool()

    # Single batched device-to-host transfer at the end.
    return list(jerseys.cpu().numpy())
