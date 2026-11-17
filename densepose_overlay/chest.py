"""Stages 3-4: place the logo in the front-torso chart and blend it."""

import numpy as np

from core.compositing import overlay_logo

BACK_TORSO = 1
FRONT_TORSO = 2
CHEST_CENTRE = (0.28, 0.41)  # (U, V), over the heart with the inner edge at centerline
CHEST_WIDTH = 0.18
TORSO_HEIGHT_TO_WIDTH = 1.4


def map_chest(labels, uv, logo_aspect):
    # U runs down the torso; V runs from image right to left on a frontal body.
    height = CHEST_WIDTH / (logo_aspect * TORSO_HEIGHT_TO_WIDTH)
    coordinates = np.stack([
        0.5 - (uv[..., 1] - CHEST_CENTRE[1]) / CHEST_WIDTH,
        0.5 + (uv[..., 0] - CHEST_CENTRE[0]) / height,
    ], axis=2).astype(np.float32)
    mask = ((labels == FRONT_TORSO) & np.isfinite(coordinates).all(axis=2)
            & (coordinates >= 0).all(axis=2) & (coordinates <= 1).all(axis=2))
    coordinates[~mask] = np.nan
    return {"uv": coordinates, "mask": mask}


def render(frame, people, logo):
    canvas = frame.copy()
    painted = 0
    aspect = logo.shape[1] / logo.shape[0]
    for person in sorted(people, key=lambda person: person["score"]):
        if (person["labels"] == FRONT_TORSO).sum() < (person["labels"] == BACK_TORSO).sum():
            continue
        x0, y0, x1, y1 = person["box"]
        table = map_chest(person["labels"], person["uv"], aspect)
        if table["mask"].sum() < 25:
            continue
        painted += int(overlay_logo(
            canvas[y0:y1, x0:x1], table, logo, reference=frame[y0:y1, x0:x1],
            jersey_mask=person["labels"] == FRONT_TORSO,
        ))
    return canvas, painted
