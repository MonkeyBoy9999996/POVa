"""Chest logo geometry for the SAM 3D Body demo.

Six small functions do all the work:

* :func:`project` - pinhole camera -> pixels.
* :func:`normals` - face and vertex normals from a mesh.
* :func:`rasterize` - software z-buffer; can also interpolate a per-vertex value.
* :func:`chest_frame` / :func:`chest_uv_table` - the chest coordinate system and
  the mesh triangles that belong to it.
* :func:`paint_logo` - sample a logo through those UVs with a depth test.

Three helpers serve the demos: :func:`square_window` and :func:`chest_window`
crop around the chest, and :func:`chest_light` builds the shading multiplier
that :func:`paint_logo` accepts.

Everything is NumPy + OpenCV; there is no renderer dependency.

The chest patch defaults and the quality defaults live at the top of this
module, so the notebook does not repeat them.  A table returned by
:func:`chest_uv_table` is plain NumPy arrays and can be reused directly.
"""

import cv2
import numpy as np

from core.compositing import illumination_field

# MHR-70 keypoint indices (used on the 3D model; YOLO uses COCO-17).
SHOULDERS = (5, 6)
HIPS = (9, 10)
# shoulder -> elbow -> wrist -> fingertip, both sides
ARMS = ((5, 7), (7, 62), (62, 50), (6, 8), (8, 41), (41, 29))

# Chest patch defaults.  The fractions are relative to the body, not the frame:
# centre 0 = shoulders, 1 = hips; size is the patch side / shoulder width.
CHEST_CENTRE = 0.32
CHEST_SIZE = 0.55
CHEST_FACING = 0.2  # minimum chest-normal component towards the camera
SKIN_OFFSET = 0.008  # metres along the vertex normals
INK_OPACITY = 0.93  # below 1 so the fabric grain shows through the print
WRINKLE = 3.0  # texture shift per unit brightness slope, so the print follows folds
CHEST_MARGIN = 1.4  # illumination window, as a multiple of the patch side


def project(points, focal, width, height):
    """Project camera-space points to pixels and return (pixels, depth)."""
    depth = np.maximum(points[:, 2], 1e-6)
    pixels = np.stack(
        [
            focal * points[:, 0] / depth + width / 2,
            focal * points[:, 1] / depth + height / 2,
        ],
        axis=1,
    )
    return pixels, points[:, 2]


def square_window(points, margin, shape):
    """(rows, cols) square around 2D points, sized from their larger extent."""
    height, width = shape
    center = points.mean(axis=0)
    half = margin * float(np.ptp(points, axis=0).max())
    y0, y1 = int(max(0, center[1] - half)), int(min(height, center[1] + half))
    x0, x1 = int(max(0, center[0] - half)), int(min(width, center[0] + half))
    return slice(y0, y1), slice(x0, x1)


def chest_window(frame, focal, shape, cam_t=None, margin=CHEST_MARGIN):
    """Rows and cols around a chest patch, for the illumination field.

    ``frame`` comes from :func:`chest_frame` and ``cam_t`` moves it into camera
    space; the patch is projected, then padded to a square of ``margin`` times
    its larger side.
    """
    center = frame["center"] if cam_t is None else frame["center"] + cam_t
    half = 0.5 * frame["size"]
    corners = np.stack(
        [
            center + half * (sx * frame["ex"] + sy * frame["ey"])
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
    )
    height, width = shape
    points, _ = project(corners, focal, width, height)
    return square_window(points, 0.5 * margin, shape)


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


def _unit_vector(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def normals(vertices, faces):
    """Unit face normals and area-weighted unit vertex normals.

    SAM 3D Body returns the vertices and the faces, not normals, so they are
    derived once here.
    """
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    face_normals = np.cross(b - a, c - a)
    vertex_normals = np.zeros_like(vertices)
    for corner in range(3):
        np.add.at(vertex_normals, faces[:, corner], face_normals)
    return _unit(vertex_normals), _unit(face_normals)


def rasterize(vertices, faces, focal, width, height, roi=None, attributes=None):
    """Z-buffer a triangle mesh.

    Returns ``depth`` and ``face_id`` images the size of ``roi`` (the whole
    frame by default).  Uncovered pixels are ``inf`` / ``-1``.  When
    ``attributes`` is an ``(N, K)`` array, the returned ``attribute`` image
    holds the barycentric interpolation of those per-vertex values at every
    covered pixel; this is how the chest pass gets a UV map.
    """
    if roi is None:
        x0, y0, x1, y1 = 0, 0, width, height
    else:
        x0, y0, x1, y1 = (int(value) for value in roi)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    shape = (y1 - y0, x1 - x0)
    depth = np.full(shape, np.inf, np.float32)
    face_id = np.full(shape, -1, np.int32)
    attribute = (
        None
        if attributes is None
        else np.zeros((*shape, attributes.shape[1]), np.float32)
    )
    pixels, z = project(vertices, focal, width, height)

    # Drop the faces that cannot touch the ROI before the Python loop: in a
    # chest crop this leaves a few hundred of the 36 874 triangles.
    corners = pixels[faces]
    near = z[faces].min(axis=1) > 0.05
    candidates = np.nonzero(
        near
        & (corners[..., 0].max(axis=1) >= x0)
        & (corners[..., 0].min(axis=1) <= x1)
        & (corners[..., 1].max(axis=1) >= y0)
        & (corners[..., 1].min(axis=1) <= y1)
    )[0]

    for index in candidates:
        a, b, c = faces[index]
        za, zb, zc = z[a], z[b], z[c]
        triangle = pixels[[a, b, c]] - [x0, y0]
        bx0 = max(int(np.floor(triangle[:, 0].min())), 0)
        bx1 = min(int(np.ceil(triangle[:, 0].max())) + 1, shape[1])
        by0 = max(int(np.floor(triangle[:, 1].min())), 0)
        by1 = min(int(np.ceil(triangle[:, 1].max())) + 1, shape[0])
        if bx1 <= bx0 or by1 <= by0:
            continue

        mask = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        cv2.fillConvexPoly(mask, np.round(triangle - [bx0, by0]).astype(np.int32), 1)
        yy, xx = np.nonzero(mask)
        if not len(xx):
            continue

        # Barycentric weights at the centre of every covered pixel.
        px = xx.astype(np.float32) + bx0 + 0.5
        py = yy.astype(np.float32) + by0 + 0.5
        (ax, ay), (bx, by), (cx, cy) = triangle
        denominator = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denominator) < 1e-9:
            continue
        wa = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denominator
        wb = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denominator
        wc = 1.0 - wa - wb
        inside = (wa > -0.05) & (wb > -0.05) & (wc > -0.05)
        pixel_z = wa * za + wb * zb + wc * zc

        gy, gx = yy + by0, xx + bx0
        closer = inside & (pixel_z < depth[gy, gx])
        if not closer.any():
            continue
        gy, gx = gy[closer], gx[closer]
        depth[gy, gx] = pixel_z[closer]
        face_id[gy, gx] = index
        if attribute is not None:
            attribute[gy, gx] = (
                wa[closer, None] * attributes[a]
                + wb[closer, None] * attributes[b]
                + wc[closer, None] * attributes[c]
            )
    return depth, face_id, attribute


def _segment_distance(points, start, end):
    """Distance from every point to a line segment."""
    axis = end - start
    t = np.clip(((points - start) @ axis) / (axis @ axis + 1e-12), 0.0, 1.0)
    return np.linalg.norm(points - (start + t[:, None] * axis), axis=1)


def chest_frame(keypoints, center_fraction=CHEST_CENTRE, size_fraction=CHEST_SIZE):
    """Chest coordinate system from the 3D shoulder and hip keypoints.

    ``ex`` runs across the shoulders, ``ey`` down the torso and ``normal`` out
    of the chest towards the camera.  ``center`` sits ``center_fraction`` of
    the way from the shoulders to the hips; ``size`` is the patch side.
    ``facing`` is the signed normal before it is flipped: positive means the
    chest points towards the camera, negative means away.
    """
    left_shoulder, right_shoulder = keypoints[list(SHOULDERS)]
    left_hip, right_hip = keypoints[list(HIPS)]
    shoulder_mid = 0.5 * (left_shoulder + right_shoulder)
    hip_mid = 0.5 * (left_hip + right_hip)

    ex = _unit_vector(left_shoulder - right_shoulder)
    ey = hip_mid - shoulder_mid
    ey = _unit_vector(ey - (ey @ ex) * ex)
    normal = _unit_vector(np.cross(ex, ey))
    facing = float(normal[2])  # signed: + = chest towards camera, - = away
    if facing > 0:  # the camera looks along +z; flip for the UV frame
        normal = -normal

    width = float(np.linalg.norm(left_shoulder - right_shoulder))
    return {
        "shoulder_mid": shoulder_mid,
        "hip_mid": hip_mid,
        "center": shoulder_mid + center_fraction * (hip_mid - shoulder_mid),
        "ex": ex,
        "ey": ey,
        "normal": normal,
        "facing": facing,
        "shoulder_width": width,
        "size": size_fraction * width,
    }


def chest_uv_table(
    vertices,
    faces,
    face_normals,
    keypoints,
    frame=None,
    normal_threshold=CHEST_FACING,
    arm_radius=0.06,
):
    """Select the chest triangles and give each one canonical UVs.

    A face belongs to the chest when its UV bounding box overlaps the unit
    square, its normal agrees with the chest normal, and it is not part of an
    arm.  The whole bounding box is tested (not the centroid) so border
    triangles stay in and the logo edge is cut by the texture, not the mesh.
    ``frame`` may be the :func:`chest_frame` already stored on the mesh record;
    when omitted it is built from ``keypoints``.

    The chest normal always points at the camera, so the same selection finds
    the visible torso surface whether the player faces the camera or away from
    it.  Only ``u`` flips: across the shoulders runs left-to-right on screen for
    a front view and right-to-left for a back view, and the logo must read the
    same either way.
    """
    frame = chest_frame(keypoints) if frame is None else frame
    relative = vertices - frame["center"]
    across = relative @ frame["ex"] * (1 if frame["facing"] > 0 else -1)
    uv = np.stack(
        [
            0.5 + across / frame["size"],
            0.5 + (relative @ frame["ey"]) / frame["size"],
        ],
        axis=1,
    )

    triangle_uv = uv[faces]
    overlaps = np.all(
        (triangle_uv.max(axis=1) > 0.0) & (triangle_uv.min(axis=1) < 1.0), axis=1
    )
    front = (face_normals @ frame["normal"]) > normal_threshold
    arm_distance = np.min(
        np.stack(
            [_segment_distance(vertices, keypoints[a], keypoints[b]) for a, b in ARMS]
        ),
        axis=0,
    )
    on_arm = arm_distance[faces].max(axis=1) < arm_radius

    selected = np.nonzero(overlaps & front & ~on_arm)[0].astype(np.int32)
    triangles = faces[selected].astype(np.int32)
    vertex_ids = np.unique(triangles).astype(np.int32)
    return {
        "triangles": triangles,
        "vertex_ids": vertex_ids,
        "vertex_uv": uv[vertex_ids].astype(np.float32),
        "face_ids": selected,
    }


def chest_light(image, mask):
    """The shading multiplier for a chest: coarse brightness plus a fine field.

    The coarse field carries the scene lighting, the ``sigma=6`` field is mixed
    in with a 0.4 power so the jersey folds also darken and lighten the print.
    """
    light = illumination_field(image, mask)
    return light * illumination_field(image, mask, sigma=6.0) ** 0.4


def paint_logo(
    image,
    vertices,
    faces,
    table,
    focal,
    logo,
    vertex_normals=None,
    illumination=None,
    supersample=2,
    aa_sigma=1.6,
    wrinkle=WRINKLE,
    skin_offset=SKIN_OFFSET,
):
    """Paint a BGRA logo through a chest UV table.

    ``vertices`` are in camera space and ``faces`` must be the same face array
    that built ``table``.  When ``vertex_normals`` is given, the vertices are
    first pushed ``skin_offset`` along those normals.  The body is z-buffered
    once in the chest ROI while carrying the per-vertex UV; at every pixel the
    nearest face wins.  If that face is a chest face the logo is sampled at its
    UV, otherwise the pixel belongs to an arm, hand or the background.  When
    ``illumination`` is given (an ``(H, W)`` multiplier such as
    ``core.compositing.illumination_field``), the logo colour is scaled by it
    before compositing, so the logo picks up the frame's shading, and the
    texture lookup is pushed ``wrinkle`` UV units along its gradient, so the
    print bends with the folds.  The ink is ``INK_OPACITY`` opaque.
    """
    height, width = image.shape[:2]
    if vertex_normals is not None:
        vertices = vertices + skin_offset * vertex_normals
    vertex_ids, uv = table["vertex_ids"], table["vertex_uv"]

    points, _ = project(vertices[vertex_ids], focal, width, height)
    margin = 60
    x0 = max(0, int(np.floor(points[:, 0].min())) - margin)
    x1 = min(width, int(np.ceil(points[:, 0].max())) + margin)
    y0 = max(0, int(np.floor(points[:, 1].min())) - margin)
    y1 = min(height, int(np.ceil(points[:, 1].max())) + margin)
    if x1 <= x0 or y1 <= y0:
        return image

    scale = supersample
    roi = (x0 * scale, y0 * scale, x1 * scale, y1 * scale)
    attributes = np.zeros((len(vertices), 2), np.float32)
    attributes[vertex_ids] = uv
    depth, face_id, uv_map = rasterize(
        vertices,
        faces,
        focal * scale,
        width * scale,
        height * scale,
        roi=roi,
        attributes=attributes,
    )

    chest_face = np.zeros(len(faces), bool)
    chest_face[table["face_ids"]] = True
    visible = np.zeros_like(depth, bool)
    has_face = face_id >= 0
    visible[has_face] = chest_face[face_id[has_face]]

    map_x = uv_map[..., 0] * (logo.shape[1] - 1)
    map_y = uv_map[..., 1] * (logo.shape[0] - 1)
    if illumination is not None:
        gy, gx = np.gradient(cv2.GaussianBlur(illumination[y0:y1, x0:x1], (0, 0), 3))
        map_x += wrinkle * (logo.shape[1] - 1) * cv2.resize(gx, uv_map.shape[1::-1])
        map_y += wrinkle * (logo.shape[0] - 1) * cv2.resize(gy, uv_map.shape[1::-1])
    rgba = cv2.remap(
        logo.astype(np.float32) / 255.0,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    alpha = rgba[..., 3] * visible * INK_OPACITY
    premultiplied = rgba[..., :3] * alpha[..., None]

    size = (x1 - x0, y1 - y0)
    premultiplied = cv2.resize(premultiplied, size, interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    if illumination is not None:
        premultiplied = premultiplied * illumination[y0:y1, x0:x1, None]
    if aa_sigma:
        alpha = cv2.GaussianBlur(alpha, (0, 0), aa_sigma)

    result = image.copy()
    region = result[y0:y1, x0:x1].astype(np.float32)
    result[y0:y1, x0:x1] = np.clip(
        premultiplied * 255.0 + region * (1.0 - alpha[..., None]), 0, 255
    ).astype(np.uint8)
    return result
