"""Pose geometry shared by the chest-logo pipelines."""

import numpy as np


def facing_2d(shoulders, hips):
    """+1 = front, -1 = back, ~0 = profile (subject's left shoulder on image right)."""
    shoulders = np.asarray(shoulders, np.float64)
    hips = np.asarray(hips, np.float64)
    across = shoulders[0] - shoulders[1]
    down = hips.mean(axis=0) - shoulders.mean(axis=0)
    return float(
        (across[0] * down[1] - across[1] * down[0])
        / (np.linalg.norm(across) * np.linalg.norm(down) + 1e-9)
    )
