"""Stages 3-4: canonical chest UVs and illumination-aware logo painting."""

from pathlib import Path

import cv2
import numpy as np

from core.compositing import illumination_field
from core.paths import DEFAULT_LOGO

CHEST_CENTRE = 0.32
CHEST_WIDTH = 0.55
TORSO_HEIGHT_TO_WIDTH = 1.6
HIP_WIDTH = 0.75
SURFACE_OFFSET = 0.18  # front/back surface distance from the joint plane / width
MIN_FACING = 0.3
UPPER_CLOTHING = 23
SHOULDERS = (5, 6)
HIPS = (11, 12)
INK_OPACITY = 0.93


def _torso_plane(points):
    points = points[::max(1, int(np.ceil(len(points) / 10000)))].astype(np.float64)
    for _ in range(4):
        origin = np.median(points, axis=0)
        _, singular, vectors = np.linalg.svd(points - origin, full_matrices=False)
        if singular[1] <= max(1e-8, singular[0] * 1e-3):
            raise ValueError("Torso surface is nearly collinear.")
        distances = np.abs((points - origin) @ vectors[-1])
        median = np.median(distances)
        mad = np.median(np.abs(distances - median))
        threshold = max(1e-6, min(median + 3 * 1.4826 * mad, np.quantile(distances, 0.85)))
        kept = points[distances <= threshold]
        if len(kept) < 30 or len(kept) == len(points):
            break
        points = kept
    origin = np.median(points, axis=0)
    _, _, vectors = np.linalg.svd(points - origin, full_matrices=False)
    return origin, vectors[-1]


def _pointmap_camera(xyz, eligible):
    """Fit u=fx*X/Z+cx and v=fy*Y/Z+cy on visible torso points."""
    y, x = np.nonzero(eligible)
    step = max(1, int(np.ceil(len(x) / 5000)))
    points = xyz[eligible][::step].astype(np.float64)
    parameters = []
    for axis, pixels in enumerate((x[::step], y[::step])):
        design = np.column_stack([points[:, axis] / points[:, 2], np.ones(len(points))])
        keep = np.ones(len(points), bool)
        for _ in range(4):
            fit, _, rank, _ = np.linalg.lstsq(design[keep], pixels[keep], rcond=None)
            if rank < 2:
                raise ValueError("Cannot estimate pointmap camera intrinsics.")
            error = np.abs(design @ fit - pixels)
            keep = error <= max(1.0, np.quantile(error, 0.8))
        parameters.append(fit)
    (fx, cx), (fy, cy) = parameters
    h, w = eligible.shape
    if not (
        np.isfinite([fx, fy, cx, cy]).all()
        and 0.1 * w < fx < 100 * max(h, w) and 0.1 * h < fy < 100 * max(h, w)
        and -w < cx < 2 * w and -h < cy < 2 * h
    ):
        raise ValueError("Implausible pointmap camera intrinsics.")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)


def _body_pose(polygon, camera, torso_ratio, observed_normal=None):
    template = np.array([
        [0.5, 0, 0], [-0.5, 0, 0],
        [-0.5 * HIP_WIDTH, torso_ratio, 0], [0.5 * HIP_WIDTH, torso_ratio, 0],
    ], np.float64)
    try:
        ok, rotations, translations, _ = cv2.solvePnPGeneric(
            template, polygon.astype(np.float64), camera, None, flags=cv2.SOLVEPNP_IPPE
        )
        seeds = list(zip(rotations, translations)) if ok else []
    except cv2.error:
        seeds = []
    # IPPE has a numerical singularity at some exactly frontal configurations.
    # The homography-initialized iterative solver supplies an independent seed.
    try:
        solved, rvec, tvec = cv2.solvePnP(
            template, polygon.astype(np.float64), camera, None, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if solved:
            seeds.append((rvec, tvec))
    except cv2.error:
        pass
    candidates = []
    for rvec, tvec in seeds:
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            continue
        try:
            rvec, tvec = cv2.solvePnPRefineLM(
                template, polygon.astype(np.float64), camera, None, rvec.copy(), tvec.copy()
            )
        except cv2.error:
            continue
        rotation, translation = cv2.Rodrigues(rvec)[0], tvec[:, 0]
        if (not np.isfinite(rotation).all() or not np.isfinite(translation).all()
                or np.any((template @ rotation.T + translation)[:, 2] <= 0)):
            continue
        projected = cv2.projectPoints(template, rvec, tvec, camera, None)[0][:, 0]
        error = float(np.linalg.norm(projected - polygon, axis=1).mean())
        if np.isfinite(error):
            candidates.append((error, rotation, translation))
    if not candidates:
        raise ValueError("Torso pose lies behind the camera.")
    height_px = np.linalg.norm(polygon[2:].mean(axis=0) - polygon[:2].mean(axis=0))
    tolerance = max(3.0, 0.08 * height_px)
    supported = [candidate for candidate in candidates if candidate[0] <= tolerance]
    if not supported:
        raise ValueError("Torso landmarks do not support a stable body pose.")
    def score(candidate):
        error, rotation, translation = candidate
        penalty = 0.0
        if observed_normal is not None:
            normal = rotation[:, 2].copy()
            if normal @ translation > 0:
                normal = -normal
            penalty = (1 - np.clip(normal @ observed_normal, -1, 1)) ** 2
        return (error / tolerance) ** 2 + penalty
    error, rotation, translation = min(supported, key=score)
    return rotation, translation


def _plane_depth(rays, normal, origin):
    denominator = rays @ normal
    return np.divide(normal @ origin, denominator,
                     out=np.full(denominator.shape, np.nan), where=np.abs(denominator) > 1e-6)


def map_chest(xyz, labels, keypoints, *, centre=CHEST_CENTRE, width=CHEST_WIDTH,
              logo_aspect=1.0, surface_tolerance=0.15, uv_smoothing=0.01,
              torso_ratio=TORSO_HEIGHT_TO_WIDTH, surface_offset=SURFACE_OFFSET):
    """Fit a fixed-size torso patch and add local pointmap relief."""
    xyz, labels = np.asarray(xyz), np.asarray(labels)
    keypoints = np.asarray(keypoints, np.float64)
    if labels.ndim != 2 or xyz.shape != (*labels.shape, 3):
        raise ValueError("XYZ and labels must share an H x W pixel grid.")
    if keypoints.shape != (17, 2) or not np.isfinite(keypoints[list(SHOULDERS + HIPS)]).all():
        raise ValueError("Expected finite COCO-17 torso keypoints on the crop grid.")
    if not (
        np.isfinite([centre, width, logo_aspect, surface_tolerance, uv_smoothing,
                     torso_ratio, surface_offset]).all()
        and 0 < centre < 1 and 0 < width <= 1 and logo_aspect > 0
        and surface_tolerance > 0 and uv_smoothing >= 0 and torso_ratio > 0
        and 0 <= surface_offset < 0.5
    ):
        raise ValueError("Invalid chest patch proportions.")
    polygon = np.float32(keypoints[[5, 6, 12, 11]])
    if not cv2.isContourConvex(polygon) or abs(cv2.contourArea(polygon)) < 25:
        raise ValueError("Torso polygon is degenerate or crossed.")
    torso = np.zeros(labels.shape, np.uint8)
    cv2.fillConvexPoly(torso, np.rint(polygon).astype(np.int32), 1)
    garment = ((labels == UPPER_CLOTHING) & np.isfinite(xyz).all(axis=2)
               & (xyz[..., 2] > 0))
    eligible = garment & torso.astype(bool)
    if eligible.sum() < 50:
        raise ValueError("Not enough visible clothing inside the torso.")
    observed_origin, observed_normal = _torso_plane(xyz[eligible])
    if observed_normal @ observed_origin > 0:
        observed_normal = -observed_normal
    camera = _pointmap_camera(xyz, eligible)
    rotation, translation = _body_pose(polygon, camera, torso_ratio, observed_normal)
    center_body = np.array([0, centre * torso_ratio, 0])
    center_camera = rotation @ center_body + translation
    facing = float(rotation[:, 2] @ (center_camera / np.linalg.norm(center_camera)))
    if abs(facing) < MIN_FACING:
        raise ValueError("Chest surface is too edge-on for a stable mapping.")
    side = 1 if facing > 0 else -1
    visible_normal = -rotation[:, 2] * side
    surface_origin = translation + surface_offset * visible_normal

    h, w = labels.shape
    y, x = np.mgrid[:h, :w]
    rays = np.stack([(x - camera[0, 2]) / camera[0, 0],
                     (y - camera[1, 2]) / camera[1, 1], np.ones((h, w))], axis=2)
    body_depth = _plane_depth(rays, rotation[:, 2], surface_origin)
    observed_depth = _plane_depth(rays, observed_normal, observed_origin)
    usable = garment & np.isfinite(body_depth) & (body_depth > 0) & np.isfinite(observed_depth)
    aligned = usable & eligible
    if aligned.sum() < 50:
        raise ValueError("Not enough surface points aligned with the fitted torso.")
    scale = float(np.median(xyz[..., 2][aligned] / body_depth[aligned]))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid pointmap/body scale alignment.")

    # Remove the decoder's global plane, which may remain camera-facing during
    # a turn. Preserve only its local relief on the independently fitted body pose.
    relief = (xyz[..., 2] - observed_depth) / scale
    corrected_depth = body_depth + relief
    canonical = (rays * corrected_depth[..., None] - translation) @ rotation
    uv = np.stack([
        0.5 + side * canonical[..., 0] / width,
        0.5 + (canonical[..., 1] - centre * torso_ratio) / (width / logo_aspect),
    ], axis=2)
    distance = np.abs((xyz - observed_origin) @ observed_normal) / scale
    visible = usable & np.isfinite(uv).all(axis=2) & (corrected_depth > 0) & (distance <= surface_tolerance)
    height_px = float(np.linalg.norm(polygon[2:].mean(axis=0) - polygon[:2].mean(axis=0)))
    sigma = uv_smoothing * height_px / torso_ratio
    if sigma > 0:
        support = cv2.GaussianBlur(visible.astype(np.float32), (0, 0), sigma)
        values = np.where(visible[..., None], uv, 0).astype(np.float32)
        uv = cv2.GaussianBlur(values, (0, 0), sigma) / np.maximum(support[..., None], 1e-8)
    mask = visible & (uv >= 0).all(axis=2) & (uv <= 1).all(axis=2)
    if mask.sum() < 25:
        raise ValueError("Too few visible pixels in the chest patch.")
    uv[~mask] = np.nan
    return {"uv": uv.astype(np.float32), "mask": mask}


def load_logo(path=DEFAULT_LOGO):
    """Load an 8-bit grayscale/BGR/BGRA asset as BGRA, retaining its proportions."""
    logo = cv2.imread(str(Path(path)), cv2.IMREAD_UNCHANGED)
    if logo is None:
        raise FileNotFoundError(f"Cannot read logo: {path}")
    if logo.dtype != np.uint8:
        raise ValueError("Use an 8-bit logo.")
    if logo.ndim == 2:
        logo = cv2.cvtColor(logo, cv2.COLOR_GRAY2BGRA)
    elif logo.shape[2] == 3:
        logo = cv2.cvtColor(logo, cv2.COLOR_BGR2BGRA)
    if logo.ndim != 3 or logo.shape[2] != 4 or min(logo.shape[:2]) < 2:
        raise ValueError("Logo must be at least 2 x 2 pixels, in grayscale, BGR or BGRA.")
    if not logo[..., 3].any():
        raise ValueError("Logo is fully transparent.")
    return logo


def _texture_footprint(uv, mask, logo_shape):
    """Texture pixels per output pixel, estimated only across valid neighbors."""
    scale = np.array([logo_shape[1] - 1, logo_shape[0] - 1], np.float32)
    steps = []
    for axis in (0, 1):
        adjacent = np.take(mask, range(mask.shape[axis] - 1), axis=axis)
        adjacent &= np.take(mask, range(1, mask.shape[axis]), axis=axis)
        distances = np.linalg.norm(np.diff(uv, axis=axis) * scale, axis=2)
        steps.append(distances[adjacent & np.isfinite(distances)])
    values = np.concatenate(steps)
    return float(np.percentile(values, 75)) if values.size else 1.0


def overlay_logo(canvas, mapping, logo, *, reference, jersey_mask, illumination=None,
                 opacity=INK_OPACITY):
    """Blend in place through the visible chest mask; return whether ink was painted."""
    if not 0 <= opacity <= 1:
        raise ValueError("Opacity must be in [0, 1].")
    if canvas.shape != reference.shape or mapping["uv"].shape != (*canvas.shape[:2], 2):
        raise ValueError("Canvas, reference and UV map must share a pixel grid.")
    if mapping["mask"].shape != canvas.shape[:2] or jersey_mask.shape != mapping["mask"].shape:
        raise ValueError("Visibility masks must match the canvas.")
    if logo.ndim != 3 or logo.shape[2] != 4 or logo.dtype != np.uint8:
        raise ValueError("Expected a uint8 BGRA logo.")
    visible = (
        mapping["mask"] & jersey_mask.astype(bool) & np.isfinite(mapping["uv"]).all(axis=2)
        & (mapping["uv"] >= 0).all(axis=2) & (mapping["uv"] <= 1).all(axis=2)
    )
    if not visible.any() or opacity == 0:
        return False

    ys, xs = np.where(visible)
    rows = slice(int(ys.min()), int(ys.max()) + 1)
    cols = slice(int(xs.min()), int(xs.max()) + 1)
    uv = mapping["uv"][rows, cols]
    mask = visible[rows, cols]
    texture = logo.astype(np.float32) / 255.0
    texture[..., :3] *= texture[..., 3:4]
    footprint = _texture_footprint(uv, mask, logo.shape)
    if footprint > 1:
        sigma = min(0.5 * np.sqrt(footprint ** 2 - 1), max(logo.shape[:2]) / 4)
        texture = cv2.GaussianBlur(texture, (0, 0), sigma)
    coordinates = np.where(mask[..., None], uv, -1).astype(np.float32)
    sampled = cv2.remap(
        texture, coordinates[..., 0] * (logo.shape[1] - 1),
        coordinates[..., 1] * (logo.shape[0] - 1), cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )
    alpha = np.clip(sampled[..., 3], 0, 1) * mask * opacity
    if not np.any(alpha > 0):
        return False
    if illumination is None:
        illumination = illumination_field(reference, jersey_mask)
        illumination *= illumination_field(reference, jersey_mask, sigma=6.0) ** 0.4
    elif illumination.shape != canvas.shape[:2] or not np.isfinite(illumination).all():
        raise ValueError("Illumination must be a finite H x W field.")
    premultiplied = sampled[..., :3] * mask[..., None] * opacity
    premultiplied *= illumination[rows, cols, None]
    region = canvas[rows, cols].astype(np.float32)
    canvas[rows, cols] = np.clip(
        np.rint(premultiplied * 255 + region * (1 - alpha[..., None])), 0, 255
    ).astype(np.uint8)
    return True
