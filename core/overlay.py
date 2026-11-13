"""Torso geometry and compositing for jersey and chest-logo overlays.

Used by ``pkh/overlay_video.py`` and available to the overlay notebooks.  Images
are uint8 BGR, masks are boolean ``[H, W]`` arrays, and all coordinates are in
original image pixels.  The two public entry points are :func:`overlay_jersey`
(replace the whole shirt with a texture) and :func:`overlay_logo` (project a
logo onto the chest).  Both reuse :mod:`core.compositing` for
illumination-aware alpha blending and only touch the player's bounding box.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.compositing import composite, illumination_field

# COCO pose indices used by the torso quad and logo projection.
SHOULDERS = [5, 6]
HIPS = [11, 12]

# Neutral reference proportions for the logo projection.  Kept fixed rather
# than derived from the current frame so the logo keeps its own aspect ratio.
TORSO_HEIGHT_TO_WIDTH = 1.5


def load_texture(path: str | Path) -> np.ndarray:
    """Load a jersey texture as BGR uint8, flattening any alpha over white."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Cannot read texture: {path}")
    if image.dtype != np.uint8:
        raise ValueError("Use an 8-bit texture image.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        alpha = image[..., 3:4].astype(np.float32) / 255.0
        return (image[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(
            np.uint8
        )
    return image[..., :3]


def load_logo(path: str | Path) -> np.ndarray:
    """Load a logo as BGRA uint8 and crop it to its visible alpha bounds."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Cannot read logo: {path}")
    if image.dtype != np.uint8:
        raise ValueError("Use an 8-bit logo image.")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    elif image.shape[2] == 3:
        image = np.dstack([image, np.full(image.shape[:2], 255, np.uint8)])
    elif image.shape[2] != 4:
        raise ValueError("Use an RGB or RGBA logo.")

    visible_y, visible_x = np.nonzero(image[..., 3])
    if not len(visible_x):
        raise ValueError("The logo is fully transparent.")
    logo = image[
        visible_y.min() : visible_y.max() + 1,
        visible_x.min() : visible_x.max() + 1,
    ]
    if min(logo.shape[:2]) < 2:
        raise ValueError("The visible logo must be at least 2 x 2 pixels.")
    return logo


def _line_y(p, q, x):
    """y coordinate of the line through ``p`` and ``q`` at a given x."""
    if abs(q[0] - p[0]) < 1e-6:
        return 0.5 * (p[1] + q[1])
    return p[1] + (x - p[0]) / (q[0] - p[0]) * (q[1] - p[1])


def torso_quad_from_mask(mask: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
    """Destination quad: mask extent tilted by the shoulder and hip lines.

    The top edge is anchored at the neck so the collar sits on the shoulders
    instead of floating above them.  Returns ``[top-left, top-right,
    bottom-right, bottom-left]`` in image pixels.
    """
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError("Cannot build a torso quad from an empty mask.")
    x1, x2 = float(xs.min()), float(xs.max()) + 1.0
    y1, y2 = float(ys.min()), float(ys.max()) + 1.0
    shoulders, hips = keypoints[SHOULDERS], keypoints[HIPS]

    neck_y = float((shoulders[0][1] + shoulders[1][1]) / 2)
    torso_h = max(1.0, y2 - y1)
    y1_eff = min(y1, neck_y + 0.05 * torso_h)

    sh1 = _line_y(shoulders[0], shoulders[1], x1)
    sh2 = _line_y(shoulders[0], shoulders[1], x2)
    hp1 = _line_y(hips[0], hips[1], x1)
    hp2 = _line_y(hips[0], hips[1], x2)
    sh_shift = y1_eff - 0.5 * (sh1 + sh2)
    hp_shift = y2 - 0.5 * (hp1 + hp2)

    return np.float32(
        [
            [x1, sh1 + sh_shift],
            [x2, sh2 + sh_shift],
            [x2, hp2 + hp_shift],
            [x1, hp1 + hp_shift],
        ]
    )


def _mask_crop(mask: np.ndarray, pad: int = 8):
    """Return a padded slice around a mask, or ``None`` when the mask is empty."""
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    h, w = mask.shape
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + 1 + pad)
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + 1 + pad)
    return slice(y1, y2), slice(x1, x2), x1, y1


def _translate(x: float, y: float) -> np.ndarray:
    return np.float32([[1, 0, -x], [0, 1, -y], [0, 0, 1]])


def overlay_jersey(
    canvas: np.ndarray,
    mask: np.ndarray,
    keypoints: np.ndarray,
    texture: np.ndarray,
    reference: np.ndarray,
    *,
    opacity: float = 1.0,
) -> np.ndarray:
    """Warp a jersey texture onto the torso quad and composite it through ``mask``.

    ``reference`` must be the original frame (not an accumulating canvas) so
    each player samples the scene illumination rather than earlier overlays.
    """
    crop = _mask_crop(mask)
    if crop is None:
        return canvas
    rows, cols, x1, y1 = crop
    tex_h, tex_w = texture.shape[:2]
    src = np.float32([[0, 0], [tex_w - 1, 0], [tex_w - 1, tex_h - 1], [0, tex_h - 1]])
    dst = torso_quad_from_mask(mask, keypoints)
    matrix = _translate(x1, y1) @ cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(
        texture,
        matrix,
        (cols.stop - cols.start, rows.stop - rows.start),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    # One light field per player, evaluated only inside the crop.
    field = illumination_field(
        reference, mask, bounds=(rows.start, rows.stop, cols.start, cols.stop)
    )
    out = canvas.copy()
    out[rows, cols] = composite(
        canvas[rows, cols],
        warped,
        mask[rows, cols],
        reference[rows, cols],
        illumination=field,
        opacity=opacity,
    )
    return out


def _project_logo_quad(
    torso_quad: np.ndarray,
    logo_aspect: float,
    logo_width_fraction: float,
    chest_fraction: float,
):
    """Return the projected chest quad for one logo aspect ratio."""
    reference_torso = np.float32(
        [[0, 0], [1, 0], [1, TORSO_HEIGHT_TO_WIDTH], [0, TORSO_HEIGHT_TO_WIDTH]]
    )
    torso_homography = cv2.getPerspectiveTransform(reference_torso, torso_quad)

    reference_chest_center = np.float32([0.5, chest_fraction * TORSO_HEIGHT_TO_WIDTH])
    vertical_space = 2 * min(
        reference_chest_center[1],
        TORSO_HEIGHT_TO_WIDTH - reference_chest_center[1],
    )
    reference_logo_width = min(logo_width_fraction, vertical_space * logo_aspect)
    reference_logo_height = reference_logo_width / logo_aspect
    unit_corners = np.float32([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])

    shoulder_distance = float(np.linalg.norm(torso_quad[1] - torso_quad[0]))
    shoulder_axis = (torso_quad[1] - torso_quad[0]) / shoulder_distance
    max_logo_width_px = logo_width_fraction * shoulder_distance

    def project(scale):
        reference_quad = (
            reference_chest_center
            + unit_corners * [reference_logo_width, reference_logo_height] * scale
        )
        projected = cv2.perspectiveTransform(
            reference_quad.astype(np.float32)[None], torso_homography
        )[0]
        width = max(
            np.linalg.norm(projected[1] - projected[0]),
            np.linalg.norm(projected[2] - projected[3]),
            np.ptp(projected @ shoulder_axis),
        )
        return projected, float(width)

    logo_quad, logo_width_px = project(1.0)
    if logo_width_px > max_logo_width_px:
        lower, upper = 0.0, 1.0
        for _ in range(30):
            middle = (lower + upper) / 2
            if project(middle)[1] <= max_logo_width_px:
                lower = middle
            else:
                upper = middle
        logo_quad, logo_width_px = project(lower)

    return logo_quad


def overlay_logo(
    canvas: np.ndarray,
    jersey_mask: np.ndarray,
    torso_points: np.ndarray,
    logo_bgra: np.ndarray,
    reference: np.ndarray,
    *,
    logo_width_fraction: float = 0.45,
    chest_fraction: float = 0.30,
    opacity: float = 1.0,
) -> np.ndarray | None:
    """Project a logo onto the chest and blend it through ``jersey_mask``.

    Returns ``None`` when the torso geometry is degenerate or the projected
    logo does not overlap the jersey, so callers can skip that player.
    """
    torso_quad = np.asarray(torso_points, np.float32).copy()
    if (
        not np.isfinite(torso_quad).all()
        or torso_quad.shape != (4, 2)
        or not cv2.isContourConvex(torso_quad.reshape(-1, 1, 2))
        or abs(cv2.contourArea(torso_quad)) < 1
    ):
        return None

    shoulder_vector = torso_quad[1] - torso_quad[0]
    body_vector = torso_quad[2:].mean(axis=0) - torso_quad[:2].mean(axis=0)
    # Resolve corner winding with the hips so the logo is not mirrored.
    if shoulder_vector[0] * body_vector[1] - shoulder_vector[1] * body_vector[0] < 0:
        torso_quad = torso_quad[[1, 0, 3, 2]]

    shoulder_distance = float(np.linalg.norm(torso_quad[1] - torso_quad[0]))
    if min(shoulder_distance, float(np.linalg.norm(body_vector))) < 1:
        return None

    logo_h, logo_w = logo_bgra.shape[:2]
    logo_aspect = (logo_w - 1) / max(1.0, float(logo_h - 1))
    logo_quad = _project_logo_quad(
        torso_quad, logo_aspect, logo_width_fraction, chest_fraction
    )
    if not np.isfinite(logo_quad).all() or abs(cv2.contourArea(logo_quad)) < 1:
        return None

    logo_corners = np.float32(
        [[0, 0], [logo_w - 1, 0], [logo_w - 1, logo_h - 1], [0, logo_h - 1]]
    )
    logo_homography = cv2.getPerspectiveTransform(logo_corners, logo_quad)
    logo_scale = min(
        np.linalg.norm(logo_quad[1] - logo_quad[0]) / (logo_w - 1),
        np.linalg.norm(logo_quad[2] - logo_quad[3]) / (logo_w - 1),
        np.linalg.norm(logo_quad[3] - logo_quad[0]) / (logo_h - 1),
        np.linalg.norm(logo_quad[2] - logo_quad[1]) / (logo_h - 1),
    )

    logo_float = logo_bgra.astype(np.float32) / 255.0
    logo_float[..., :3] *= logo_float[..., 3:4]
    # Prefilter in source space before strong downscaling.
    if logo_scale < 1:
        sigma = 0.5 * (1 / logo_scale - 1)
        logo_float = cv2.GaussianBlur(logo_float, (0, 0), sigmaX=sigma, sigmaY=sigma)

    # The logo is clipped by the jersey mask, so its visible pixels always lie
    # inside the padded mask crop.
    crop = _mask_crop(jersey_mask)
    if crop is None:
        return None
    rows, cols, x1, y1 = crop
    matrix = _translate(x1, y1) @ logo_homography
    warped = cv2.warpPerspective(
        logo_float,
        matrix,
        (cols.stop - cols.start, rows.stop - rows.start),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    mask_crop = jersey_mask[rows, cols]
    alpha = np.clip(warped[..., 3], 0, 1) * mask_crop.astype(np.float32) * opacity
    if not np.any(alpha > 0):
        return None

    field = illumination_field(
        reference,
        jersey_mask,
        bounds=(rows.start, rows.stop, cols.start, cols.stop),
    )
    premultiplied = warped[..., :3] * field[..., None] * mask_crop[..., None]
    blended = np.clip(
        np.rint(
            premultiplied * 255
            + canvas[rows, cols].astype(np.float32) * (1 - alpha[..., None])
        ),
        0,
        255,
    ).astype(np.uint8)
    out = canvas.copy()
    out[rows, cols] = blended
    return out
