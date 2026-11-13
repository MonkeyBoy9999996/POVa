"""Low-frequency illumination field for compositing.

Shared by the logo and jersey notebooks and by the PKH video script.
Only numpy + OpenCV is used.
"""

from __future__ import annotations

import cv2
import numpy as np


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