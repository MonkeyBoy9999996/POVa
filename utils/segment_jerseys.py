"""Shared YOLO-pose / SAM2 jersey segmentation for notebooks and video.

Images are uint8 BGR arrays. Masks and geometry use original image coordinates.
Models are loaded explicitly and reused across calls; importing does not load weights.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from ultralytics import SAM, YOLO
from ultralytics.engine.results import Results

from model_paths import model_path


@dataclass(frozen=True)
class SegmentationOptions:
    """Cleanup settings; image/logo workflows enable both cleanup passes by default."""

    keypoint_confidence: float = 0.5
    use_person_mask: bool = True
    subtract_shorts: bool = True


@dataclass
class JerseySegment:
    mask: np.ndarray  # Boolean [height, width], including disconnected visible regions.
    detection_index: int  # Row in the accompanying YOLO pose result.
    bbox: np.ndarray  # [x1, y1, x2, y2] in original image pixels.
    keypoints: np.ndarray
    keypoint_confidence: np.ndarray

    @property
    def torso_points(self) -> np.ndarray:
        """Anatomical left shoulder, right shoulder, right hip, left hip (COCO order)."""
        return self.keypoints[[5, 6, 12, 11]].copy()


@dataclass
class ImageSegmentation:
    pose: Results  # Retains boxes and all detected keypoints.
    jerseys: list[JerseySegment]
    pose_seconds: float
    segmentation_seconds: float

    @property
    def masks(self) -> list[np.ndarray]:
        return [jersey.mask for jersey in self.jerseys]


def init_yolo(weights="yolo26n-pose.pt", *, device=None) -> YOLO:
    model = YOLO(model_path(weights), verbose=False)
    return model.to(device) if device is not None else model


def init_sam(
    weights="sam2.1_t.pt",
    *,
    device=None,
    imgsz=1024,
    compile_encoder=False,
    compile_mode="default",
) -> SAM:
    device = device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint = model_path(weights)
    sam = SAM(checkpoint)
    predictor_class = sam.task_map["segment"]["predictor"]
    predictor = predictor_class(
        overrides={
            "model": checkpoint,
            "device": device,
            "imgsz": imgsz,
            "save": False,
            "verbose": False,
        }
    )
    predictor.setup_model(sam.model)
    sam.predictor = predictor
    # All players and optional cleanup passes share one image embedding.
    if compile_encoder:
        encoder = predictor.model.image_encoder
        encoder.forward = torch.compile(encoder.forward, mode=compile_mode)
    return sam


def bf16_enabled(device, use_bf16=True) -> bool:
    return use_bf16 and torch.device(device).type == "cuda" and torch.cuda.is_bf16_supported()


def synchronize(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(torch.device(device))


@torch.inference_mode()
def segment_players(
    image, pose_result: Results, sam_model: SAM, *, options: SegmentationOptions = SegmentationOptions()
) -> list[JerseySegment]:
    """Segment each eligible pose; retain its detection index and original-pixel geometry."""
    if pose_result.keypoints is None or pose_result.keypoints.conf is None:
        return []

    # Zero-based COCO pose indices; coordinates refer to original image pixels.
    SHOULDERS = [5, 6]
    HIPS = [11, 12]
    KNEES = [13, 14]
    WRISTS = [9, 10]
    NOSE = [0]
    ELBOWS = [7, 8]
    SLEEVES_TORSO = SHOULDERS + ELBOWS

    h, w = image.shape[:2]
    all_bboxes, all_points, all_labels = [], [], []

    # Preserve original detection indices after rejecting uncertain poses.
    kept, kept_pts, kept_conf = [], [], []

    # 1) Direct jersey segmentation
    for row, (points, confidence) in enumerate(
        zip(
            pose_result.keypoints.xy.cpu().numpy(),
            pose_result.keypoints.conf.cpu().numpy(),
        )
    ):
        if confidence[SLEEVES_TORSO].min() < options.keypoint_confidence:  # skip low confidence poses
            continue

        points = points.copy()
        hips_ok = confidence[HIPS].min() >= options.keypoint_confidence
        if hips_ok:
            hips = points[HIPS]
        else:
            # Close-up shots often crop the hips (or the detector loses them).
            # Keep the upper-body pose instead of dropping the player entirely,
            # and estimate a hip line from the shoulder width so the jersey
            # prompt still covers the visible torso down to the frame edge.
            shoulder_width = float(np.linalg.norm(points[6] - points[5]))
            if not np.isfinite(shoulder_width) or shoulder_width <= 1.0:
                continue
            hips = points[SHOULDERS] + np.float32([0.0, 1.15 * shoulder_width])
            points[HIPS] = hips

        # Include elbows to cover sleeves; pad sideways and above the shoulders.
        torso_pts = np.vstack([points[SHOULDERS], points[ELBOWS], hips])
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
        left_hip, right_hip = hips
        # Positive prompts near the waist complement the two shoulder prompts.
        left_mid = left_hip * 0.8 + left_shoulder * 0.2
        right_mid = right_hip * 0.8 + right_shoulder * 0.2

        pos_pts = [
            left_shoulder.tolist(),
            right_shoulder.tolist(),
            left_mid.tolist(),
            right_mid.tolist(),
        ]
        # Negative prompts discourage selecting hands, face, or the lower body.
        # Keep a fixed count (hands + face + knees) so all prompt groups have
        # the same length and can be batched into one SAM2 tensor.
        neg_pts = [
            points[index].tolist() for index in WRISTS + NOSE + KNEES
        ]

        # One group per person: box + include points (1) + exclude points (0).
        all_bboxes.append(torso_box)
        all_points.append(pos_pts + neg_pts)
        all_labels.append([1] * len(pos_pts) + [0] * len(neg_pts))

        kept.append(row)
        kept_pts.append(points)
        kept_conf.append(confidence)

    if not all_bboxes:
        return []

    # Each frame needs a fresh embedding; jersey/person/shorts prompts share it.
    # Batch the players together to avoid encoding the image once per player.
    sam_model.predictor.reset_image()
    sam_model.predictor.set_image(image)
    result = sam_model.predictor(image, bboxes=all_bboxes, points=all_points, labels=all_labels)[0]
    if result.masks is None:
        return []
    jerseys = result.masks.data.bool()
    # Boolean masks stay on the GPU: True means the pixel belongs to the jersey.
    # Never attach a mask to a guessed player when the predictor loses alignment.
    if len(jerseys) != len(kept):
        raise RuntimeError("SAM2 returned a different number of masks than player prompts.")
    # Optional SAM2 pass: intersect jerseys with predicted person silhouettes.
    # This can refine the rectangle clip, at the cost of another prediction.
    if options.use_person_mask and pose_result.boxes is not None:
        person_boxes = pose_result.boxes.xyxy.cpu().numpy()[kept]
        person = sam_model.predictor(image, bboxes=person_boxes)[0]
        if person.masks is not None and len(person.masks.data) == len(jerseys):
            jerseys &= person.masks.data.bool()

    if options.subtract_shorts:
        # Optional SAM2 pass to remove lower-body spill near the waistband.
        shorts_boxes, shorts_points, shorts_rows = [], [], []
        for row, (points, confidence) in enumerate(zip(kept_pts, kept_conf)):
            if confidence[KNEES].min() < options.keypoint_confidence:
                continue
            hips, knees = points[HIPS], points[KNEES]
            torso_h = hips[:, 1].max() - points[SHOULDERS][:, 1].min()
            x1 = min(hips[:, 0].min(), knees[:, 0].min())
            x2 = max(hips[:, 0].max(), knees[:, 0].max())
            pad = 0.35 * (x2 - x1)
            y1 = hips[:, 1].max()
            y2 = max(knees[:, 1].max(), y1 + 0.45 * torso_h)
            shorts_boxes.append([max(0, x1 - pad), y1, min(w, x2 + pad), min(h, y2)])
            # Include points 20% and 80% along each hip-to-knee segment.
            shorts_points.append([(hip + f * (knee - hip)).tolist() for f in (0.2, 0.8) for hip, knee in zip(hips, knees)])
            shorts_rows.append(row)

        if shorts_boxes:
            shorts = sam_model.predictor(
                image,
                bboxes=shorts_boxes,
                points=shorts_points,
                labels=[[1, 1, 1, 1]] * len(shorts_boxes),
            )[0]
            if shorts.masks is not None and len(shorts.masks.data) == len(shorts_boxes):
                # Only players with reliable knees have a shorts prompt. AND
                # with the inverse shorts mask removes pixels from those rows.
                jerseys[shorts_rows] &= ~shorts.masks.data.bool()
    # One batched device-to-host transfer after all GPU mask operations.
    masks = jerseys.cpu().numpy()
    boxes = pose_result.boxes.xyxy.cpu().numpy()
    return [
        JerseySegment(
            mask=mask,
            detection_index=detection_index,
            bbox=boxes[detection_index].copy(),
            keypoints=points.copy(),
            keypoint_confidence=confidence.copy(),
        )
        for mask, detection_index, points, confidence in zip(masks, kept, kept_pts, kept_conf)
    ]


def segment_jerseys(
    image,
    pose_result: Results,
    sam_model: SAM,
    use_person_mask: bool = False,
    substract_shorts: bool = False,
) -> list[np.ndarray]:
    """Backward-compatible wrapper around segment_players.

    Returns a list of boolean jersey masks (one per eligible pose), matching
    the original notebook interface.
    """
    options = SegmentationOptions(
        keypoint_confidence=0.5,
        use_person_mask=use_person_mask,
        subtract_shorts=substract_shorts,
    )
    segments = segment_players(image, pose_result, sam_model, options=options)
    return [seg.mask for seg in segments]


@torch.inference_mode()
def process_image(
    image,
    pose_model,
    sam_model,
    *,
    device=None,
    yolo_imgsz=640,
    options: SegmentationOptions = SegmentationOptions(),
    use_bf16=False,
    compile_yolo=False,
    compile_mode="default",
) -> ImageSegmentation:
    """Run a BGR image through both models, returning masks, geometry and timings.

    Models are reused; loading, display and file I/O are outside these timings.
    Initial compilation is included; callers can run warmup calls before measuring.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("Expected a non-empty BGR image with three channels.")
    device = device if device is not None else sam_model.predictor.device
    synchronize(device)
    start = perf_counter()
    pose = pose_model.predict(
        image,
        device=device,
        imgsz=yolo_imgsz,
        verbose=False,
        save=False,
        compile=compile_mode if compile_yolo else False,
    )[0]
    synchronize(device)
    after_pose = perf_counter()
    precision = torch.autocast("cuda", dtype=torch.bfloat16) if bf16_enabled(device, use_bf16) else nullcontext()
    with precision:
        jerseys = segment_players(image, pose, sam_model, options=options)
    synchronize(device)
    return ImageSegmentation(pose, jerseys, after_pose - start, perf_counter() - after_pose)
