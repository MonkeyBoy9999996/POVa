"""Shared illumination and UV texture compositing with NumPy and OpenCV."""


from pathlib import Path

import cv2
import numpy as np

from core.paths import DEFAULT_LOGO

INK_OPACITY = 0.93

FIT_BUT_BLUE_RGB = (0, 169, 224)


def illumination_field(reference, mask, sigma=25.0, lo=0.55, hi=1.6):
    """Return the low-frequency brightness of ``reference``, normalized in ``mask``.

    Parameters
    ----------
    reference : (H, W, 3) uint8 BGR image
        The *original* frame.  Sample illumination here rather than from an
        accumulating canvas that already contains other overlays.
    mask : (H, W) bool or uint8
        Region whose mean brightness becomes 1.0.  For a jersey this is the
        jersey mask; for a logo, pass the jersey mask as well.
    sigma : float
        Gaussian blur sigma in pixels.  Large enough to keep scene lighting
        (shadows, highlights) and discard fabric detail.
    lo, hi : float
        Clamp range for the returned multiplier.

    Returns
    -------
    (H, W) float32 field with values in ``[lo, hi]``.
    """
    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    field = cv2.GaussianBlur(gray, (0, 0), sigma)
    inside = mask.astype(bool)
    if inside.any():
        field = field / (float(field[inside].mean()) + 1e-6)
    return np.clip(field, lo, hi)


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


def fit_blue_logo(logo):
    """Return a copy of a BGRA logo with its red ink recoloured FIT BUT blue.

    The flat red lands exactly on ``FIT_BUT_BLUE_RGB`` while each red pixel
    keeps its value (shading) and relative saturation, so antialiased
    red-to-white edges become blue-to-white edges.  The alpha channel is
    copied unchanged.
    """
    if logo.dtype != np.uint8 or logo.ndim != 3 or logo.shape[2] != 4:
        raise ValueError("Expected a uint8 BGRA logo.")
    hsv = cv2.cvtColor(logo[..., :3].astype(np.float32) / 255.0, cv2.COLOR_BGR2HSV)
    hue, saturation, value = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((hue < 25.0) | (hue > 335.0)) & (saturation > 0.2)
    recoloured = logo.copy()
    if not red.any():
        return recoloured
    base_saturation = float(np.median(saturation[red]))
    base_value = float(np.median(value[red]))
    blue = cv2.cvtColor(
        np.float32([[[FIT_BUT_BLUE_RGB[2], FIT_BUT_BLUE_RGB[1], FIT_BUT_BLUE_RGB[0]]]])
        / 255.0,
        cv2.COLOR_BGR2HSV,
    )[0, 0]
    hue[red] = blue[0]
    saturation[red] = np.clip(
        saturation[red] * blue[1] / max(base_saturation, 1e-6), 0.0, 1.0
    )
    value[red] = np.clip(value[red] * blue[2] / max(base_value, 1e-6), 0.0, 1.0)
    recoloured[..., :3] = np.clip(
        np.rint(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR) * 255), 0, 255
    ).astype(np.uint8)
    return recoloured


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
