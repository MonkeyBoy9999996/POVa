"""Alpha compositing with low-frequency illumination transfer.

Shared by the logo and jersey notebooks and by the video preview script.
Only numpy + OpenCV is used.  ``cv2.seamlessClone`` is deliberately not used:
it solves in the gradient domain, so flat logo and kit colours are washed out
towards the colour at the mask boundary.
"""

from __future__ import annotations

import cv2
import numpy as np


def illumination_field(reference, mask, sigma=25.0, lo=0.55, hi=1.6, bounds=None):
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
    bounds : (y1, y2, x1, x2), optional
        Only evaluate this half-open image region.  The blur is computed on the
        region plus a ``3 * sigma`` halo, which covers the kernel radius, so the
        result matches a full-frame blur while touching far fewer pixels.  The
        returned field then covers just the region.

    Returns
    -------
    (H, W) float32 field with values in ``[lo, hi]``.
    """
    if bounds is None:
        gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        field = cv2.GaussianBlur(gray, (0, 0), sigma)
        inside = mask.astype(bool)
        if inside.any():
            field = field / (float(field[inside].mean()) + 1e-6)
        return np.clip(field, lo, hi)

    height, width = reference.shape[:2]
    y1, y2, x1, x2 = (int(value) for value in bounds)
    halo = int(np.ceil(3.0 * sigma))
    ey1, ey2 = max(0, y1 - halo), min(height, y2 + halo)
    ex1, ex2 = max(0, x1 - halo), min(width, x2 + halo)
    gray = (
        cv2.cvtColor(reference[ey1:ey2, ex1:ex2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        / 255.0
    )
    blurred = cv2.GaussianBlur(gray, (0, 0), sigma)[y1 - ey1 : y2 - ey1, x1 - ex1 : x2 - ex1]
    inside = mask[y1:y2, x1:x2].astype(bool)
    if inside.any():
        blurred = blurred / (float(blurred[inside].mean()) + 1e-6)
    return np.clip(blurred, lo, hi)


def composite(
    canvas,
    patch,
    mask,
    reference,
    *,
    alpha=None,
    illum_mask=None,
    illumination=None,
    feather=4.0,
    erode=2,
    opacity=1.0,
):
    """Alpha-composite ``patch`` onto ``canvas`` through ``mask``.

    ``patch`` is multiplied by a low-frequency illumination field sampled from
    ``reference`` before blending, so flat textures pick up the scene's
    shading while their own colours are preserved.

    Parameters
    ----------
    canvas : (H, W, 3) uint8 BGR
        Accumulating output image.
    patch : (H, W, 3) uint8 BGR
        Full-frame patch, already warped to the target region.
    mask : (H, W) bool or uint8
        Region to composite.  Also the default illumination-normalization
        region.
    reference : (H, W, 3) uint8 BGR
        Original frame used to sample illumination.
    alpha : (H, W) float32, optional
        Precomputed alpha in ``[0, 1]`` (for example a warped RGBA logo).
        When given, ``feather`` and ``erode`` are ignored.
    illum_mask : (H, W) bool or uint8, optional
        Region used to normalize illumination.  Defaults to ``mask``.  For a
        logo, pass the full jersey mask so normalization is stable.
    illumination : (H, W) float32, optional
        Precomputed field matching ``canvas``; use when compositing several
        crops from the same frame so the light field is only filtered once.
    feather : float
        Gaussian sigma for the mask edge when ``alpha`` is not given.
    erode : int
        Erode the mask by this many pixels before feathering, keeping the
        blend inside the silhouette.
    opacity : float
        Global alpha multiplier in ``[0, 1]``.

    Returns
    -------
    (H, W, 3) uint8 BGR
    """
    if alpha is None:
        hard = mask.astype(np.uint8)
        if erode:
            hard = cv2.erode(hard, np.ones((2 * erode + 1, 2 * erode + 1), np.uint8))
        alpha = cv2.GaussianBlur(hard.astype(np.float32), (0, 0), feather)
        peak = float(alpha.max())
        if peak > 0:
            alpha = alpha / peak

    alpha = np.clip(alpha.astype(np.float32) * float(opacity), 0.0, 1.0)
    field = (
        illumination_field(reference, mask if illum_mask is None else illum_mask)
        if illumination is None
        else illumination
    )
    lit = np.clip(patch.astype(np.float32) * field[..., None], 0, 255)
    out = canvas.astype(np.float32) * (1.0 - alpha[..., None]) + lit * alpha[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)
