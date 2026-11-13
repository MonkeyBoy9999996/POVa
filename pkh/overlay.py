"""PKH-specific chest-logo geometry and compositing.

Used by ``pkh/overlay_video.py``.  Images are uint8 BGR, masks are boolean
``[H, W]`` arrays, and all coordinates are in original image pixels.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from core.compositing import illumination_field

# Neutral reference proportions for the logo projection.  Kept fixed rather
# than derived from the current frame so the logo keeps its own aspect ratio.
TORSO_HEIGHT_TO_WIDTH = 1.5

# Logo placement, shared by the overlay function.
LOGO_WIDTH_FRACTION = 0.45   # max logo width as a fraction of shoulder width
CHEST_FRACTION = 0.30        # chest centre height as fraction of torso height


def load_logo(path: str | Path) -> np.ndarray:
    """Read the logo as BGRA."""
    logo = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if logo is None:
        raise FileNotFoundError(f"Cannot read logo: {path}")
    if logo.ndim == 2:
        return cv2.cvtColor(logo, cv2.COLOR_GRAY2BGRA)
    if logo.shape[2] == 3:
        return cv2.cvtColor(logo, cv2.COLOR_BGR2BGRA)
    return logo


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


def _project_logo_quad(
    torso_quad: np.ndarray,
    logo_aspect: float,
):
    """Return the projected chest quad for one logo aspect ratio."""
    reference_torso = np.float32(
        [[0, 0], [1, 0], [1, TORSO_HEIGHT_TO_WIDTH], [0, TORSO_HEIGHT_TO_WIDTH]]
    )
    torso_homography = cv2.getPerspectiveTransform(reference_torso, torso_quad)

    reference_chest_center = np.float32(
        [0.5, CHEST_FRACTION * TORSO_HEIGHT_TO_WIDTH]
    )
    vertical_space = 2 * min(
        reference_chest_center[1],
        TORSO_HEIGHT_TO_WIDTH - reference_chest_center[1],
    )
    reference_logo_width = min(LOGO_WIDTH_FRACTION, vertical_space * logo_aspect)
    reference_logo_height = reference_logo_width / logo_aspect
    unit_corners = np.float32([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])

    shoulder_distance = float(np.linalg.norm(torso_quad[1] - torso_quad[0]))
    shoulder_axis = (torso_quad[1] - torso_quad[0]) / shoulder_distance
    max_logo_width_px = LOGO_WIDTH_FRACTION * shoulder_distance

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
        scale = max_logo_width_px / max(logo_width_px, 1e-6)
        logo_quad, _ = project(scale)

    return logo_quad


def overlay_logo(
    canvas: np.ndarray,
    jersey_mask: np.ndarray,
    torso_points: np.ndarray,
    logo_bgra: np.ndarray,
    reference: np.ndarray,
) -> bool:
    """Project a logo onto the chest and blend it through ``jersey_mask``.

    Blends directly onto ``canvas`` (mutated in place) and returns ``True``
    when a logo was painted, ``False`` when the geometry is degenerate or
    the logo does not overlap the jersey.
    """
    torso_quad = np.asarray(torso_points, np.float32).copy()
    if (
        not np.isfinite(torso_quad).all()
        or torso_quad.shape != (4, 2)
        or abs(cv2.contourArea(torso_quad)) < 1
    ):
        return False

    shoulder_vector = torso_quad[1] - torso_quad[0]
    body_vector = torso_quad[2:].mean(axis=0) - torso_quad[:2].mean(axis=0)
    # Resolve corner winding with the hips so the logo is not mirrored.
    if shoulder_vector[0] * body_vector[1] - shoulder_vector[1] * body_vector[0] < 0:
        torso_quad = torso_quad[[1, 0, 3, 2]]

    shoulder_distance = float(np.linalg.norm(torso_quad[1] - torso_quad[0]))
    if min(shoulder_distance, float(np.linalg.norm(body_vector))) < 1:
        return False

    logo_h, logo_w = logo_bgra.shape[:2]
    logo_aspect = (logo_w - 1) / max(1.0, float(logo_h - 1))
    logo_quad = _project_logo_quad(torso_quad, logo_aspect)
    if not np.isfinite(logo_quad).all() or abs(cv2.contourArea(logo_quad)) < 1:
        return False

    logo_corners = np.float32(
        [[0, 0], [logo_w - 1, 0], [logo_w - 1, logo_h - 1], [0, logo_h - 1]]
    )
    logo_homography = cv2.getPerspectiveTransform(logo_corners, logo_quad)
    logo_scale = np.sqrt(abs(cv2.contourArea(logo_quad)) / max(1.0, logo_w * logo_h))

    logo_float = logo_bgra.astype(np.float32) / 255.0
    logo_float[..., :3] *= logo_float[..., 3:4]
    # Prefilter in source space before strong downscaling.
    if logo_scale < 1:
        sigma = 0.5 * (1 / logo_scale - 1)
        logo_float = cv2.GaussianBlur(logo_float, (0, 0), sigmaX=sigma, sigmaY=sigma)

    crop = _mask_crop(jersey_mask)
    if crop is None:
        return False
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
    alpha = np.clip(warped[..., 3], 0, 1) * mask_crop.astype(np.float32)
    if not np.any(alpha > 0):
        return False

    field = illumination_field(reference, jersey_mask)[rows.start:rows.stop, cols.start:cols.stop]
    premultiplied = warped[..., :3] * field[..., None] * mask_crop[..., None]
    blended = np.clip(
        np.rint(
            premultiplied * 255
            + canvas[rows, cols].astype(np.float32) * (1 - alpha[..., None])
        ),
        0,
        255,
    ).astype(np.uint8)
    canvas[rows, cols] = blended
    return True