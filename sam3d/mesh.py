"""Stage 2: the SAM 3D Body estimator and the per-person mesh record.

Loading happens on the first call, never on import, so ``--help`` and argument
errors in the video script stay fast.  :func:`body_mesh` is the only place that
turns an estimator output into the arrays the chest pass reads.
"""

import numpy as np

from core.paths import MODELS_DIR
from sam3d.chest import chest_frame, chest_uv_table, normals

SAM3D_DIR = MODELS_DIR / "sam-3d-body-dinov3"
CHECKPOINTS = (
    SAM3D_DIR / "model.ckpt",
    SAM3D_DIR / "assets/mhr_model.pt",
    SAM3D_DIR / "model_config.yaml",
)


def load_estimator(directory=SAM3D_DIR):
    """The estimator and the MHR face array shared by every body."""
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

    model, model_cfg = load_sam_3d_body(
        str(directory / "model.ckpt"),
        device="cuda",
        mhr_path=str(directory / "assets/mhr_model.pt"),
    )
    estimator = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=model_cfg)
    return estimator, np.asarray(estimator.faces).astype(np.int64)


def body_mesh(output, faces):
    """One ``process_one_image`` output as the arrays the chest pass reads."""
    vertices = output["pred_vertices"].astype(np.float64)
    # The estimator returns vertices and faces, so the normals are derived here.
    vertex_normals, face_normals = normals(vertices, faces)
    return {
        "vertices": vertices,
        "vertices_cam": vertices + output["pred_cam_t"],
        "vertex_normals": vertex_normals,
        "face_normals": face_normals,
        "focal": float(output["focal_length"]),
        "keypoints_3d": output["pred_keypoints_3d"],
        "cam_t": output["pred_cam_t"],
        "frame": chest_frame(output["pred_keypoints_3d"]),
    }


def chest_tables(people, faces):
    """One chest UV table per person, built once for each facing.

    Every MHR mesh shares one topology and the UVs are body-relative, so the
    table of the largest player facing a given way serves the others.  A front
    and a back table cannot be merged: they select different triangles, and a
    front table paints nothing on a back-facing body.  Records must carry
    ``area``, the box area used to pick the representative.
    """

    def build(side):
        group = [p for p in people if (p["frame"]["facing"] > 0) == side]
        sample = max(group, key=lambda p: p["area"])
        return chest_uv_table(
            sample["vertices"],
            faces,
            sample["face_normals"],
            sample["keypoints_3d"],
            frame=sample["frame"],
        )

    built = {}
    tables = []
    for person in people:
        side = person["frame"]["facing"] > 0
        if side not in built:
            built[side] = build(side)
        tables.append(built[side])
    return tables
