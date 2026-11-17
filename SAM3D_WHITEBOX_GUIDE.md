# SAM 3D Body Chest-Logo Overlay — Whitebox Study Guide

> **Temporary, untracked study aid.** This file is documentation only. No `.py`
> source was modified while producing it. It describes the `sam3d` pipeline as
> it exists on branch `sam3d` at the time of writing.
>
> **Audience:** a human reading offline on a train, plus a small local language
> model (e.g. Qwen3.5-2B) that will be fed sections of this file and snippets of
> the source. Every tensor shape, unit, sign convention and constant is stated
> explicitly. Formulas are written in plain ASCII/Unicode rather than heavy
> LaTeX so a 2B model can parse them.

**Contents**

- **Part 1 — Theory:** §1 dataflow · §2 camera model · §3 mesh and chest UV ·
  §4 z-buffer rasterizer · §5 texture, light, folds, compositing · §6 temporal
  behaviour.
- **Part 2 — Code:** §2.1 `overlay_video.py` · §2.2 `detect.py` ·
  §2.3 `mesh.py` · §2.4 `chest.py` · §2.5 shared `core` helpers ·
  §2.6 package init · §2.7 one-frame call trace · §2.8 notebook vs video.
- **Part 3 — Revision:** §3.1 shapes · §3.2 constants · §3.3 conventions ·
  §3.4 self-check · §3.5 twelve things · §3.6 glossary · §3.7 limits.

Section numbers are scoped by part: Part 1 uses §1–§6 (theory), Part 2 uses
§2.1–§2.8 (one file per subsection), Part 3 uses §3.1–§3.7 (revision).
Cross-references from Part 2 name the part when the number could be ambiguous
(e.g. "Part 1 §3.4").

---

## 0. How to read this guide

The pipeline answers one question:

> Given a broadcast frame and a box around a football player, where on the
> image should each pixel of a flat logo go, so that the logo looks printed on
> that player's chest (or back) and is hidden by arms in front of it?

The answer used here is: **reconstruct a 3D body mesh, define a 2D coordinate
system on the chest surface, and render the logo through it with a depth test.**

Three ideas carry the whole implementation. If you understand these three, you
understand the code:

1. **A body-relative `(u, v)` coordinate system.** For every mesh vertex we can
   compute where it sits on a rectangle laid over the chest. The rectangle is
   anchored to the 3D shoulder and hip keypoints, so it turns with the torso.
2. **A z-buffer over the whole body.** For every pixel we keep the nearest mesh
   triangle. If that triangle is a chest triangle, paint; if it is an arm, a
   hand or the far side of the body, do not paint. This is what replaces a
   segmentation mask.
3. **A UV texture lookup.** Once every pixel knows its `(u, v)`, sampling the
   logo is a single `cv2.remap`. Folds are faked by shifting the lookup along
   the gradient of a smoothed brightness field.

Everything else is plumbing: YOLO boxes, model loading, CLI, video writer.

### 0.1 Symbols used throughout

| Symbol | Meaning | Units / shape |
|---|---|---|
| `W`, `H` | frame width and height | pixels (1920, 1080 in the example) |
| `f` | pinhole focal length | pixels (2202.907 for 1920×1080) |
| `P = (X, Y, Z)` | a 3D point in **camera space** | metres |
| `(u_px, v_px)` | a 2D point in the image | pixels, origin top-left |
| `V` | mesh vertices | `(18439, 3)` float64, metres |
| `F` | mesh triangles (faces) | `(36874, 3)` int64, vertex indices |
| `N_v`, `N_f` | number of vertices / faces | 18439 / 36874 |
| `c` | chest patch centre | `(3,)` metres |
| `e_x`, `e_y`, `n` | chest frame axes | `(3,)` unit vectors |
| `s` | chest patch side length | metres (`0.55 × shoulder width`) |
| `u, v` | texture coordinates inside the logo | `[0, 1]`, `(0,0)` = logo top-left |
| `p` | probability / confidence | `[0, 1]` |

### 0.2 Repository state at the time of writing

`git status --porcelain` on branch `sam3d`:

```text
 M .gitignore
 M README.md
 M requirements.txt
 M sam3d/overlay_video.py     <- tracked, modified (was a scaffold)
?? install_sam3d.sh
?? notebooks/sam3d_chest_demo.ipynb
?? sam3d/chest.py             <- new, untracked
?? sam3d/detect.py            <- new, untracked
?? sam3d/mesh.py              <- new, untracked
```

Python files covered by this guide, in **logical execution order**:

| Order | File | Git state | Responsibility |
|---|---|---|---|
| 1 | `sam3d/overlay_video.py` | modified | CLI, per-frame orchestration, video I/O |
| 2 | `sam3d/detect.py` | untracked | YOLO-Pose + pose gate |
| 3 | `sam3d/mesh.py` | untracked | SAM 3D Body loading, per-person mesh record, table cache |
| 4 | `sam3d/chest.py` | untracked | all geometry, rasterization, shading, compositing |
| — | `core/paths.py` | committed | path resolution (imported by the above) |
| — | `core/compositing.py` | committed | `illumination_field` (imported by `chest.py`) |
| — | `sam3d/__init__.py` | committed, empty | makes `sam3d` a package |

Non-Python changes (listed for completeness, not walked through): `.gitignore`
adds `.venv/`, `*.ckpt`, `*.npz`, `third_party/`, `models/`; `requirements.txt`
adds the SAM 3D Body inference extras; `README.md` documents the method;
`install_sam3d.sh` is the one-command installer.

There are no uncommitted `.py` files outside `sam3d/`, and the repository has no
`shared/` directory; the shared helpers live in `core/` and are committed.

### 0.3 Environment facts that affect the code

- Interpreter: `.venv/bin/python` (Python 3.14). There is no `python` on `PATH`.
- `torch 2.14.1+cu130`, GPU `NVIDIA GeForce RTX 4060 Laptop GPU`, 8188 MiB.
- SAM 3D Body needs CUDA (the estimator hard-codes `device="cuda"`), about
  3.5 GB of VRAM, and runs at roughly 3.3 s/frame for one person.
- Third-party code is **not installed**; it is imported from
  `third_party/sam-3d-body` by putting that folder on `sys.path`.
- Checkpoints: `models/sam-3d-body-dinov3/model.ckpt` (2.0 GiB),
  `assets/mhr_model.pt` (664 MiB), `model_config.yaml` (1.5 KiB).
- Logo: `data/assets/but_logo.png`, `(512, 512, 4)` uint8 BGRA.

> **Three common misconceptions, corrected up front.**
>
> 1. There is **no `chest_uv_map.npz` on disk**. `.gitignore` ignores `*.npz`
>    as a precaution, but the current code builds the UV table in memory, once
>    per facing per frame, and reuses it within that frame (`mesh.chest_tables`).
> 2. There is **no per-triangle `cv2.getAffineTransform` / `cv2.warpAffine`**.
>    Triangles are rasterized per pixel with barycentric weights; the texture is
>    sampled once at the end with `cv2.remap`.
> 3. There is **no temporal smoothing or tracking**. Every frame is independent.
>    Jitter is a documented property, not a bug that was hidden.

### 0.4 Chunking this guide for a small companion model

Every `##` and `###` section is written to stand alone. For a 2B model, feed
one subsection plus the relevant function at a time. Two chunks are especially
useful as a glossary to attach to any other chunk:

- §0.1 (symbols) and Part 3 §3.1 (shapes);
- the "twelve things" list in Part 3 §3.5.

If the model loses the thread, prepend this one-paragraph reset:

> Camera space has `+x` right, `+y` down, `+z` into the scene; all lengths are
> metres; the mesh has 18 439 vertices and 36 874 triangles with fixed
> topology; `facing > 0` means the player faces the camera; `u, v` are the
> chest texture coordinates in `[0, 1]`; the logo is 512×512 BGRA.

---

# Part 1 — End-to-End Theory & Geometry

## 1. System dataflow

### 1.1 One frame, stage by stage

```text
 INPUT
   frame: np.ndarray (H, W, 3) uint8, BGR, e.g. (1080, 1920, 3)
     |
     |  sam3d.detect.detect(yolo, frame)
     |    - YOLO26n-pose at conf 0.25, default inference size 640
     |    - 17 COCO keypoints + confidences per person
     |    - pose gate: 4 torso keypoints confident, shoulders wide enough,
     |      torso inside the frame
     v
 boxes: list of (4,) float32  [x1, y1, x2, y2] in pixels
     |
     |  sam3d.overlay_video.reconstruct(estimator, faces, frame, boxes)
     |    - convert the frame BGR -> RGB once
     |    - for each box, one estimator call (one person at a time)
     v
 per-person record (a plain dict)
   vertices_cam     (18439, 3) float64  camera space, metres
   vertex_normals   (18439, 3) float64  unit, area-weighted
   face_normals     (36874, 3) float64  unit
   focal            float               pixels
   keypoints_3d     (70, 3)   float32   body-local, metres
   cam_t            (3,)      float32   metres
   frame            dict                chest coordinate system
   area             float               box area, used to pick a representative
     |
     |  sam3d.mesh.chest_tables(people, faces)
     |    - one table per facing (front / back), built from the largest player
     v
 chest table (shared by every person of that facing)
   triangles   (344, 3) int32   global vertex indices of selected triangles
   vertex_ids  (199,)   int32   sorted unique vertices used by those triangles
   vertex_uv   (199, 2) float32 UV of each of those vertices
   face_ids    (344,)   int32   global face indices of the selected triangles
     |
     |  sam3d.overlay_video.render(frame, people, faces, logo)
     |    - chest_window() per person -> union mask -> chest_light()
     |    - paint_logo() per person
     v
 OUTPUT
   frame: np.ndarray (H, W, 3) uint8 BGR with logos composited
     |
     |  cv2.VideoWriter (fourcc "mp4v", source FPS, no audio)
     v
   output .mp4
```

The `344` / `199` values are measured on the `0836.png` example; the table
sizes `T` and `V` depend on the frame's pose and body shape.

### 1.2 What is deliberately absent

| Component present in `pkh` | Present in `sam3d`? | Why |
|---|---|---|
| SAM 2.1 jersey mask | **No** | the mesh surface itself is the support region |
| Planar homography | **No** | the mesh is genuinely 3D, so no plane is assumed |
| Optical flow / tracking | **No** | out of scope; each frame is independent |
| Depth from a depth camera | **No** | depth is the mesh's own camera-space `Z` |
| Stored detections | **No** | every frame runs YOLO and SAM 3D Body again |

The only shared components with the other two methods are
`core/paths.py` (paths) and `core/compositing.py` (brightness field).

### 1.3 Two invariants worth memorising

**Invariant A — UVs are body-relative.** The chest `(u, v)` of a vertex does not
depend on where the player is in the image, only on the player's own anatomy
and pose. Therefore the same table can be applied to every body with the same
topology.

**Invariant B — depth is camera-space `Z` in metres.** It is not a
normalised disparity, so `Z` comparisons are valid across the whole body, and
`Z` also drives the projection scale `f / Z`.

---

## 2. Camera model and 3D-to-2D projection

### 2.1 Three coordinate spaces

```text
 BODY-LOCAL SPACE                    CAMERA SPACE
 (what pred_vertices gives)          (body-local + pred_cam_t)

   +y down                             +y down
   +x right                            +x right
   +z ?                                +z away from camera (depth)
   origin near the feet                origin at the camera centre
   units: metres                       units: metres

             vertices_cam = vertices + cam_t          (broadcast add)
```

The model internally flips the `y` and `z` axes of the raw MHR output
(`verts[..., [1, 2]] *= -1` in `third_party/.../sam3d_body.py`). After that
flip, the body-local axes are **parallel to the camera axes**. There is no
extra rotation to apply: translating by `pred_cam_t` is enough to enter camera
space. This is why `sam3d` never builds a rotation matrix for the body.

> **Verified example** (frame `0836.png`, 1920×1080, player #1):
> `pred_vertices` bounding box is `[-0.542, -1.711, -0.624]` to
> `[0.531, -0.055, 0.211]` metres, `pred_cam_t = (-0.974, 0.968, 5.192)`.
> Adding the translation puts the body at `Z ≈ 4.6 … 5.4 m` in front of the
> camera. The `y` range `-1.71 … -0.06` means the body-local origin is near the
> ground and `+y` points down, so the head is at negative `y`.

### 2.2 Pinhole projection from first principles

A pinhole camera maps a 3D point `P = (X, Y, Z)` to the image by similar
triangles. The image plane sits at distance `f` in front of the camera centre:

```text
                     image plane
              x = -W/2           x = +W/2
                +-------------------+
                |                   |
       Y=0 -----+---------C---------+-----  (C = principal point)
                |         |         |
                |         |         |
                +-------------------+
                          |  ^
                     Z    |  |
                          |  | ray to P
                          | /
                          |/
                       camera  -----> +X
                          |
                          v +Y (down)
```

For a point at depth `Z`, the projected offsets from the principal point are
`f·X/Z` and `f·Y/Z`:

```text
 u_px = f * X / Z + W / 2
 v_px = f * Y / Z + H / 2
```

`(W/2, H/2)` is the principal point: the image centre. `Z` must be positive
(the point must be in front of the camera).

### 2.3 Where `f` comes from (important detail)

SAM 3D Body is called **without** real camera intrinsics
(`cam_int=None`), and no FOV estimator is configured. The library therefore
falls back to this default (`prepare_batch.py`, shown in shorthand):

```text
[[ sqrt(H^2 + W^2),  0,              W / 2 ],
 [ 0,                sqrt(H^2 + W^2), H / 2 ],
 [ 0,                0,              1     ]]
```

So:

```text
 f = sqrt(W^2 + H^2)
```

For 1920×1080: `sqrt(1920² + 1080²) = 2202.907… px`. This exact value is
printed by the notebook and returned by the estimator as `focal_length`.
For 1280×720 it would be `1468.6 px`.

Consequences:

- `f` is **not** the broadcast camera's true focal length. It is a synthetic
  value derived from the image diagonal.
- The projection is nevertheless self-consistent: the estimator derives its
  camera condition from this default and returns the same value as
  `focal_length`, so projecting with the same `f` and centre puts the mesh back
  on the player.
- Changing the frame size changes `f`, so never hard-code 2202.9; always read
  `output["focal_length"]` or recompute `sqrt(W² + H²)`.

### 2.4 The code: `chest.project`

`sam3d/chest.py:45-55`:

```python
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
```

What it does:

- Input `points`: `(N, 3)` camera-space metres. Output: `pixels (N, 2)` and
  `depth (N,)`. The dtype follows the input: float64 when called with
  `vertices_cam` (float64), float32 when called with the float32 chest-frame
  corners in `chest_window`.
- `depth = max(Z, 1e-6)` guards against division by zero and negative `Z`.
  Pixels are computed with the guarded depth, but the **returned** depth is the
  true, unguarded `Z`. That is intentional: the rasterizer needs the sign of
  `Z` to drop triangles behind the camera (`min(Z) > 0.05`), which the clamped
  value would hide.
- If a vertex is behind the camera, its pixel coordinate is meaningless (it
  becomes enormous because the depth is clamped), but the near-plane test
  removes every triangle that touches it before those coordinates are used for
  anything.
- The centre is `(width/2, height/2)`, matching the library's default
  intrinsics exactly.

### 2.5 The `+0.008 m` normal offset

The mesh is a *skin* surface, not a cloth surface. A logo placed exactly on the
skin is coplanar with it and z-fights in the depth test. `paint_logo` therefore
pushes every vertex outward along its vertex normal before projecting:

```text
 vertices_lifted[i] = vertices_cam[i] + skin_offset * vertex_normal[i]
 skin_offset = 0.008 m = 8 mm
```

Effects:

- The lifted surface is 8 mm closer to the camera, so it wins the depth test
  against the skin at the same pixel (no z-fighting).
- It slightly increases the projected size: a point at depth `Z` moves to
  `Z - 0.008`, so the scale factor `f/Z` grows by about `0.008/Z`. At `Z = 5 m`
  that is 0.16 %, i.e. under 1 pixel for a 70 px patch. Negligible but real.
- The offset is applied to **all** vertices, including arms, but arms are not
  chest faces, so it does not change occlusion except by the same sub-pixel
  amount.

### 2.6 Worked numeric example

For player #1 in `0836.png`:

```text
 f            = 2202.907 px
 cam_t        = (-0.974, 0.968, 5.192) m
 shoulder w   = 0.327 m
 patch side s = 0.55 * 0.327 = 0.180 m
 depth Z      ≈ 5.19 m
 patch size   ≈ f * s / Z = 2202.907 * 0.180 / 5.192 ≈ 76 px
 skin offset  ≈ f * 0.008 / Z ≈ 3.4 px toward the camera
```

So the logo is expected to cover roughly a 76×76 px square before perspective
foreshortening. That number is a useful sanity check when debugging: a logo
that is suddenly 200 px wide means the table or the depth is wrong.

---

## 3. MHR fixed topology and the chest `(U, V)` parameterisation

### 3.1 The mesh is fixed

MHR (Meta Human Rig) in this checkpoint has:

```text
 vertices: 18439, (18439, 3) float32 in the checkpoint (cast to float64 here)
 faces:    36874 triangles, (36874, 3) int32 (cast to int64 here)
 native texture coordinates: 19455 × 2 and 36874 × 3 triangle indices
```

The topology (which vertex index is which anatomical point, and which triples
form a triangle) is **identical for every reconstructed body**. Shape and pose
change the vertex positions, never the indexing. This is the property that
makes a single UV table reusable.

> **Why not use MHR's native texture coordinates?** They exist
> (`mesh.texcoords`, `mesh.texcoord_faces`) and describe a full-body texture
> atlas. The project needs a *small, canonical, shoulder-anchored rectangle*
> that (a) is guaranteed centred on the chest, (b) can be mirrored for a back
> view, and (c) has a known physical side length in metres so the logo scale is
> comparable across methods. The atlas offers none of that directly, so the
> code builds its own `(u, v)` from keypoints instead.

### 3.2 Keypoints

SAM 3D Body returns 70 keypoints (`pred_keypoints_3d`, `(70, 3)`), called
MHR-70. The indices used by `chest.py`:

| Index | Name | Used for |
|---|---|---|
| 5 | left shoulder | `e_x`, shoulder width |
| 6 | right shoulder | `e_x`, shoulder width |
| 9 | left hip | `e_y` |
| 10 | right hip | `e_y` |
| 7, 8 | left / right elbow | arm exclusion |
| 62, 41 | left / right wrist | arm exclusion |
| 50, 29 | left / right middle fingertip | arm exclusion (hand proxy) |

YOLO, by contrast, uses **COCO-17**, where shoulders are 5, 6 and hips are
11, 12. `sam3d/detect.py` defines `COCO_SHOULDERS`, `COCO_HIPS`; `sam3d/chest.py`
defines the MHR-70 `SHOULDERS = (5, 6)` and `HIPS = (9, 10)`. They look similar
but are different skeletons. Do not mix them.

### 3.3 Building the chest frame

`chest_frame` turns four 3D points into an orthonormal frame plus a centre and
a size. In ASCII, for a front view (the player faces the camera, so their
anatomical left shoulder appears on the **image right**):

```text
                 image left                        image right
                      |                                 |
 kp6 (right shoulder) *---------------------------------* kp5 (left shoulder)
                      |                                 |
                      |             torso               |
                      |                                 |
 kp10 (right hip)     *---------------------------------* kp9 (left hip)

        shoulder_mid = (kp5 + kp6) / 2
        hip_mid      = (kp9 + kp10) / 2
        e_x          = unit(kp5 - kp6)          -> points image right
        e_y          = unit(hip_mid - shoulder_mid, orthogonal to e_x)
                                                -> points down the torso
        n_raw        = unit(e_x x e_y)          -> points away from the camera
        centre       = shoulder_mid + 0.32 * (hip_mid - shoulder_mid)
        size         = 0.55 * |kp5 - kp6|
```

The `e_y` step is Gram–Schmidt orthogonalisation:

```text
 e_y_raw = hip_mid - shoulder_mid
 e_y     = unit( e_y_raw - (e_y_raw · e_x) * e_x )
```

so `e_x ⟂ e_y`, both unit length, and `n_raw = e_x × e_y` is unit as well.

`chest.py:200-233`:

```python
def chest_frame(keypoints, center_fraction=CHEST_CENTRE, size_fraction=CHEST_SIZE):
    """Chest coordinate system from the 3D shoulder and hip keypoints.
    ...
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
```

### 3.4 The sign convention (`facing`) — read this twice

This is the single most confusing part of the code, so here is the full
derivation with the actual axes.

Camera axes: `+x` image right, `+y` image down, `+z` away from the camera.
A right-handed cross product then satisfies `x × y = z`.

**Front view** (player's chest towards the camera):

```text
 anatomical left shoulder appears on the image right  ->  e_x ≈ (+1, 0, 0)
 hip_mid - shoulder_mid points down                    ->  e_y ≈ ( 0,+1, 0)
 n_raw = e_x × e_y = (+1,0,0) × (0,+1,0) = (0,0,+1)    -> points AWAY from camera
 facing = n_raw · z = +1                               -> positive = front view
 the code then flips: n = -n_raw = (0,0,-1)            -> points AT the camera
```

**Back view** (player's back towards the camera):

```text
 anatomical left shoulder appears on the image left    ->  e_x ≈ (-1, 0, 0)
 e_y                                                   ->  ( 0,+1, 0)
 n_raw = (-1,0,0) × (0,+1,0) = (0,0,-1)                -> points AT the camera
 facing = -1                                           -> negative = back view
 no flip: n = n_raw = (0,0,-1)                         -> points AT the camera
```

So, after the `if facing > 0: normal = -normal` line:

- `n` **always points towards the camera**, for both front and back views.
- `facing > 0` means "front view" (the player's chest faces the camera).
- `facing < 0` means "back view".
- The raw vector `n_raw` points the opposite way from `n` in a front view.
  The docstring's phrase "positive means the chest points towards the camera"
  is shorthand for "the player's chest faces the camera", not a statement about
  the raw vector's direction. Keep this distinction clear when reasoning.

`|facing|` is the cosine of the angle between the raw normal and the view axis.
`|facing| ≈ 1` is a square-on view; `|facing| ≈ 0` is a profile. The video drops
`|facing| < 0.3` (about 72.5° from square-on, i.e. within ~17.5° of profile).

### 3.5 The `(u, v)` formula

For every vertex `p` (all 18439 of them, not just the chest):

```text
 d      = p - centre
 across = (d · e_x) * ( +1 if facing > 0 else -1 )
 u      = 0.5 + across / size
 v      = 0.5 + (d · e_y) / size
```

Properties:

- `u = v = 0.5` at the patch centre.
- `u = 0` and `u = 1` are half a patch side to the left and right of the centre;
  same for `v` vertically. So `[0,1]²` is exactly the patch square.
- `v` increases downward (because `e_y` points down), so `v = 0` is the top of
  the logo and `v = 1` the bottom.
- The sign switch mirrors `u` for a back view. For a back view `e_x` points
  image-left, so `d · e_x` grows to the image left; multiplying by `-1` makes it
  grow to the image right. Result: `u` always increases left-to-right **on
  screen**, so the logo reads correctly from either side.
- `v` is **not** mirrored. A back view keeps the logo upright, which is the
  intended "readable print" behaviour, not a physically exact transfer through
  the fabric.

### 3.6 Selecting chest triangles

Not every triangle should receive the logo. `chest_uv_table` applies three
independent filters and keeps a triangle only if all pass.

```text
 filter 1: UV bounding-box overlap
           the triangle's (u,v) bounding box intersects (0,1) x (0,1)
           -> the triangle is at least partly inside the patch

 filter 2: orientation
           face_normal · n > 0.2
           -> the triangle faces the camera (front chest for a front view,
              back for a back view); thresholds out the sides and the far side

 filter 3: not an arm
           max over the triangle's 3 vertices of
             (distance from vertex to the nearest arm bone segment)
           >= 0.06 m
           -> the triangle is not entirely within 6 cm of a shoulder-elbow-
              wrist-fingertip line
```

```text
           (0,1) top
             +-----------+
             |  /|  /|   |     each cell is a mesh triangle
             | / | / |   |     kept if any part lies inside the square
             |/  |/  |   |
             +-----------+ (1,1)
        (0,0)              (1,0)
                 u ->
```

Filter 1 tests the **whole triangle bounding box**, not the centroid. That
keeps border triangles that straddle the square edge. Their vertices may have
`u < 0` or `u > 1`; the logo texture lookup then falls outside the image and
becomes transparent (`BORDER_CONSTANT` with alpha 0). In other words, **the
texture cuts the logo edge, not the mesh topology**, so the visible logo is a
clean square even though the selected mesh region is ragged.

Filter 3 uses `_segment_distance`, the point-to-segment distance:

```text
 axis = end - start
 t    = clip( ((p - start) · axis) / (axis · axis), 0, 1 )
 dist = | p - (start + t * axis) |
```

The six arm segments are:

```text
 (5, 7)   left shoulder  -> left elbow
 (7, 62)  left elbow     -> left wrist
 (62, 50) left wrist     -> left middle fingertip
 (6, 8)   right shoulder -> right elbow
 (8, 41)  right elbow    -> right wrist
 (41, 29) right wrist    -> right middle fingertip
```

`arm_distance` is computed per **vertex** (min over the six segments), then
`on_arm = arm_distance[faces].max(axis=1) < 0.06`. Using `max` (all three
vertices close to an arm) is conservative: a triangle is excluded only when it
is clearly part of an arm. Using `min` would eat into the shoulder.

`chest.py:236-292`:

```python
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
    ...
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
```

Returned shapes and meanings:

| Key | Shape | Meaning |
|---|---|---|
| `triangles` | `(T, 3)` int32 | global **vertex** indices of each selected triangle |
| `vertex_ids` | `(V,)` int32 | sorted unique vertices used by those triangles |
| `vertex_uv` | `(V, 2)` float32 | `(u, v)` of each vertex in `vertex_ids` |
| `face_ids` | `(T,)` int32 | global **face** indices of the selected triangles |

`np.unique` sorts, so `vertex_ids` is ascending. The notebook relies on that
when it uses `np.searchsorted(vertex_ids, triangles)` to map global indices to
local rows for plotting.

### 3.7 One table per facing, per frame

All meshes share topology, so the UV **values** are reusable. But the
**selection** (filters 1–3) depends on the pose and the body shape. Building a
table for every person every frame would be wasteful, so `mesh.chest_tables`
builds at most two tables per frame, one per facing, from the **largest player
of that facing**:

```text
 people with facing > 0  -> front table, built from the largest such player
 people with facing < 0  -> back table,  built from the largest such player
```

The largest player is normally the broadcast subject, so the subject gets a
table built from their own mesh, and background players reuse the subject's
selection. Approximation: a background player whose proportions or pose differ
from the representative gets UVs that were computed on someone else, so their
logo may sit slightly off-centre or scale slightly differently. That is a
documented trade-off, not an accident.

Front and back tables **cannot be merged**: they select different triangles
(the front surface vs the back surface), and a front table paints nothing on a
back-facing mesh.

The cache is a dict keyed by the boolean `facing > 0`, local to one call. It is
**not** persisted across frames, and the `.npz` mentioned in some earlier notes
does not exist.

### 3.8 Why the frame can be built in body-local space

`chest_frame` is called with `output["pred_keypoints_3d"]`, which is in
body-local space (before `cam_t` is added). The axes `e_x`, `e_y`, `n` are
**directions**, and translation does not change directions, so those axes are
also correct in camera space. Only the **centre** needs the translation:

- `chest_uv_table` subtracts `frame["center"]` from `vertices` (also
  body-local) — consistent, correct.
- `chest_window` needs the patch position on screen, so it adds `cam_t` to the
  centre before projecting.
- `paint_logo` receives `vertices_cam` (camera space) but only uses the UV
  values from the table, so no translation is needed inside it.

If you ever pass `vertices_cam` to `chest_uv_table` together with a body-local
`frame`, every UV will be shifted by `cam_t · e_x / size` etc. Keep the spaces
consistent.

---

## 4. Z-buffer occlusion and triangle rasterization

### 4.1 Why a depth buffer at all

The logo must be hidden by anything in front of the chest: a crossed forearm, a
hand, the far side of the torso at a steep angle, or another part of the same
body. A 2D mask cannot express "this forearm is in front of that chest",
because the forearm and the chest overlap in image space. A depth buffer can.

The trick is that the **whole body** is rasterized, not just the chest. Every
pixel in the chest region learns which triangle is nearest. If that triangle
belongs to the chest, paint; otherwise leave the pixel alone.

```text
            image (chest region)
      +-----------------------------+
      |        background           |
      |     ...................     |
      |     .   chest mesh    .     |      depth test at each pixel:
      |     .   (logo here)   .     |        nearest triangle wins
      |     .        forearm  .     |      forearm is nearer -> its face_id
      |     .          ####   .     |        is not a chest face -> no logo
      |     ...................     |
      +-----------------------------+
```

This replaces SAM 2.1 entirely. The price is that the support region is the
**estimated mesh**, not the observed fabric. If the mesh is too wide, the logo
can spill onto the background, because no silhouette mask clips it.

### 4.2 Which triangles are rasterized

`rasterize` first projects **all 18439 vertices** once:

```python
pixels, z = project(vertices, focal, width, height)
```

Then it culls faces that cannot touch the region of interest (ROI), before the
Python loop:

```python
corners = pixels[faces]
near = z[faces].min(axis=1) > 0.05
candidates = np.nonzero(
    near
    & (corners[..., 0].max(axis=1) >= x0)
    & (corners[..., 0].min(axis=1) <= x1)
    & (corners[..., 1].max(axis=1) >= y0)
    & (corners[..., 1].min(axis=1) <= y1)
)[0]
```

- `near`: every vertex of the face must be at least 5 cm in front of the
  camera. This removes triangles that straddle or sit behind the camera plane,
  where projection is undefined.
- The four bounding-box tests keep only faces whose projected bounding box
  overlaps the ROI. In a chest crop this reduces 36 874 triangles to a few
  hundred.

### 4.3 Rasterizing one triangle

For each candidate face, the code:

1. Takes its three projected corners `a, b, c` in full-image pixels.
2. Subtracts the ROI origin `(x0, y0)` so coordinates are local to the ROI.
3. Computes the integer bounding box of the triangle, clipped to the ROI.
4. Fills a small `uint8` mask with `cv2.fillConvexPoly`.
5. For every covered pixel, computes barycentric weights and interpolates
   depth (and UV).
6. Writes the pixel only if its interpolated `Z` is smaller than the stored
   `Z`.

`chest.py:147-190` (the loop body):

```python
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
```

### 4.4 Barycentric coordinates, derived

For a triangle with 2D corners `A, B, C`, any point `P` inside can be written

```text
 P = wa * A + wb * B + wc * C        with  wa + wb + wc = 1
```

`wa`, `wb` are the **areas** of the sub-triangles opposite the corresponding
vertex, divided by the area of `ABC`. The code computes twice-signed-area via
the 2×2 determinant:

```text
 denominator = (By - Cy)(Ax - Cx) + (Cx - Bx)(Ay - Cy)   (= 2 * signed area(ABC))
 wa = [ (By - Cy)(Px - Cx) + (Cx - Bx)(Py - Cy) ] / denominator
 wb = [ (Cy - Ay)(Px - Cx) + (Ax - Cx)(Py - Cy) ] / denominator
 wc = 1 - wa - wb
```

> **Per-triangle affine warp vs barycentric interpolation.** A common way to
> texture one triangle is `cv2.getAffineTransform` from the logo's triangle
> corners to the projected corners, then `cv2.warpAffine` into a small buffer.
> That is mathematically the same mapping as interpolating UVs with barycentric
> weights (both are affine inside a triangle). This code uses the barycentric
> form because it handles every triangle in a single depth-tested pass and
> writes the UV map once per pixel; there is no per-triangle source/destination
> warp in the codebase.

Checks: `P = A` gives `wa = 1`; `P = B` gives `wb = 1`; `P = C` gives
`wc = 1`. If the three points are collinear, `|denominator| < 1e-9` and the
triangle is skipped — a division-by-zero guard.

Three rasterization details:

- `inside` uses `> -0.05`, i.e. pixels up to 5 % of a barycentric unit outside
  the triangle are still accepted. This is conservative rasterization: adjacent
  triangles overlap slightly at shared edges, so no pinholes appear. The depth
  test resolves the double-covered pixels.
- `cv2.fillConvexPoly` fills the triangle after rounding its corners to integer
  pixels. A triangle smaller than a pixel can therefore cover no pixel at all;
  `if not len(xx): continue` skips it. At normal broadcast resolution this only
  affects sliver triangles at silhouette edges, where skipping is the right
  behaviour.
- `depth` starts at `+inf`, so the first face always wins; ties use `<`, so a
  later face at exactly the same depth does **not** overwrite (first wins).

### 4.5 Attribute interpolation (how pixels get UVs)

`rasterize` can carry one extra per-vertex array of shape `(N, K)`. When it
does, it allocates

```python
attribute = (
    None
    if attributes is None
    else np.zeros((*shape, attributes.shape[1]), np.float32)
)
```

`attributes.shape[1]` is the `K` used in this explanation: 2 for a UV map.

and at every covered pixel writes the barycentric blend of the three corner
values:

```text
 attribute[pixel] = wa * attr[A] + wb * attr[B] + wc * attr[C]
```

For the logo pass, `K = 2` and the attribute is `(u, v)`, so the result is a
`(h, w, 2)` **UV map**: every pixel of the chest region knows its position in
the logo image.

Only chest vertices have meaningful UVs; all other vertices are left at
`(0, 0)` by the zero-initialised `attributes` array. That is harmless because
non-chest pixels are masked out by `face_id`, not by the UV value.

### 4.6 Why there is no backface culling

`rasterize` does not discard triangles whose normal points away from the
camera. For a closed mesh this is safe: the far surface is always behind the
near surface at the same pixel, so the z-test rejects it. Removing backface
culling also means a hole or an inverted patch in the estimated mesh shows the
far surface instead of empty space, which is a graceful failure.

The visible surface is therefore chosen purely by depth, which is exactly what
an occlusion buffer needs.

### 4.7 Two approximations to be honest about

1. **Depth is interpolated linearly in screen space**, `z = wa·za + wb·zb + wc·zc`.
   Perspective-correct interpolation would interpolate `1/z`. For small
   triangles (a few pixels across) the error is negligible, but it is not exact.
2. **UVs are also interpolated linearly in screen space**, not
   perspective-correctly. The same argument applies: with 36 874 triangles over
   a human body, each chest triangle is only a few pixels, so the texture warp
   is visually correct. It would be wrong for a coarse mesh with huge triangles.

### 4.8 Supersampling

The entire chest pass is rasterized at `supersample = 2` in both axes:

```python
scale = supersample
roi = (x0 * scale, y0 * scale, x1 * scale, y1 * scale)
depth, face_id, uv_map = rasterize(
    vertices,
    faces,
    focal * scale,
    width * scale,
    height * scale,
    roi=roi,
    attributes=attributes,
)
```

Multiplying `focal`, `width` and `height` by the same factor is a uniform scale
of the whole camera, so the projection is identical, just at double resolution.
The UV map is therefore `(2h, 2w, 2)`. After sampling, the premultiplied colour
and alpha are downsampled with `cv2.INTER_AREA`, which is a box average and
therefore a correct anti-aliasing filter. A final `GaussianBlur` on alpha
(`aa_sigma = 1.6`) feathers the edge further.

Why it matters: without supersampling, a 76 px logo has hard, stair-stepped
triangle edges. With 2× and area downsampling, the geometry edge is smooth and
the logo edge does not shimmer as the player moves.

---

## 5. Texture sampling, lighting, folds and compositing

### 5.1 From UV to logo pixels

The UV map holds values in `[0, 1]` on the patch. The logo is `512×512`, so:

```text
 map_x = u * (logo_width  - 1) = u * 511
 map_y = v * (logo_height - 1) = v * 511
```

`cv2.remap(logo, map_x, map_y, INTER_LINEAR, BORDER_CONSTANT, borderValue=(0,0,0,0))`
then builds an RGBA sample image `(2h, 2w, 4)` float32 in `[0, 1]`.
`borderValue=(0,0,0,0)` means every sample outside the logo is transparent.
Because border triangles can have `u < 0` or `u > 1`, this is what clips the
logo to a clean square.

`chest.py:367-380`:

```python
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
```

Note `np.gradient` returns derivatives in the order `(d/dy, d/dx)`, hence the
assignment `gy, gx = ...`. `cv2.resize` takes `(width, height)`, hence
`uv_map.shape[1::-1]`.

### 5.2 The fold ("wrinkle") heuristic

There is no cloth simulation and no per-pixel surface normal from the image.
Instead, the code uses the **gradient of a smoothed brightness field** as a
proxy for the local fold direction:

```text
 shift_x = WRINKLE * (logo_w - 1) * d(brightness)/dx
 shift_y = WRINKLE * (logo_h - 1) * d(brightness)/dy
```

- A fold usually appears as a bright ridge next to a dark valley, i.e. a strong
  brightness gradient.
- Shifting the texture lookup along that gradient makes the printed pattern
  bend towards the bright side, which reads as a fold over the print.
- The gradient is heavily smoothed twice (the illumination field is already
  blurred at `sigma=25` and `sigma=6`; the gradient itself is computed after a
  further `GaussianBlur(..., 3)`), so the displacement varies slowly across the
  chest. The logo bends; it does not scramble.
- `WRINKLE = 3.0` is deliberately strong. It is a look parameter, not a
  calibrated physical quantity.

This is an **image-space** effect. It is applied identically to front and back
views and does not depend on the mesh. In the report, describe it as a cheap
fold proxy layered on top of the geometric projection, not as a physical cloth
model.

### 5.3 The illumination field

`core/compositing.py` (committed, shared with `pkh`; docstring omitted):

```python
def illumination_field(reference, mask, sigma=25.0, lo=0.55, hi=1.6):
    gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    field = cv2.GaussianBlur(gray, (0, 0), sigma)
    inside = mask.astype(bool)
    if inside.any():
        field = field / (float(field[inside].mean()) + 1e-6)
    return np.clip(field, lo, hi)
```

Step by step:

1. Convert BGR uint8 to grayscale float in `[0, 1]`
   (`0.114·B + 0.587·G + 0.299·R`, OpenCV's weights).
2. Blur with a Gaussian of `sigma` pixels. `sigma=25` keeps scene lighting and
   discards fabric detail; `sigma=6` keeps coarser folds.
3. Divide by the mean **inside the mask**, so the average multiplier in the
   region is 1. This makes the field a relative shading correction, not an
   absolute brightness.
4. Clip to `[0.55, 1.6]` so a specular highlight or a black background cannot
   blow up the result.

The 1e-6 in the denominator is a division-by-zero guard for an all-black mask.

`sam3d.chest.chest_light` combines two scales:

```python
def chest_light(image, mask):
    light = illumination_field(image, mask)
    return light * illumination_field(image, mask, sigma=6.0) ** 0.4
```

- The coarse field (`sigma=25`) carries the scene lighting: a shadow across the
  chest darkens the whole logo.
- The fine field (`sigma=6`) is raised to the power `0.4`, which compresses its
  dynamic range (values below 1 move toward 1, values above 1 also move toward
  1), then multiplied in. It adds local fold shading without doubling the
  contrast.
- The product's mean is approximately 1 over the mask (not exactly, because the
  two fields are normalised separately and then clipped).

In the video, the mask is the **union of every person's chest window**:

```python
tables = chest_tables(people, faces)
chest_mask = np.zeros(frame.shape[:2], bool)
for person in people:
    window = chest_window(
        person["frame"], person["focal"], frame.shape[:2], person["cam_t"]
    )
    chest_mask[window] = True
light = chest_light(frame, chest_mask)
```

So a frame with two players normalises the brightness over both chests
together. Cheap, and usually fine because broadcast lighting is global. With a
single player it is exactly that player's chest window.

### 5.4 The chest window

`chest_window` projects the four corners of the chest patch (in camera space)
and pads the result to a square. It is used only for the illumination mask, not
for painting.

```python
center = frame["center"] if cam_t is None else frame["center"] + cam_t
half = 0.5 * frame["size"]
corners = np.stack(
    [
        center + half * (sx * frame["ex"] + sy * frame["ey"])
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
)
points, _ = project(corners, focal, width, height)
return square_window(points, 0.5 * margin, shape)
```

`square_window` uses the larger of the two projected extents:

```python
center = points.mean(axis=0)
half = margin * float(np.ptp(points, axis=0).max())
```

With `CHEST_MARGIN = 1.4`, the call passes `margin = 0.7`, so
`half = 0.7 × extent` and the window side is `1.4 × extent`. The window is
clamped to the frame.

Important: the four corners lie in the patch's **tangent plane**, not on the
curved body surface, so the window is a flat-square approximation. It is only
used to choose where to measure lighting, so the approximation is harmless.

### 5.5 Premultiplied alpha compositing

`chest.py:381-396`:

```python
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
```

The compositing equation, per pixel and per colour channel:

```text
 out = C_logo * alpha * light + I * (1 - alpha)

 where
   C_logo  = logo RGB / 255                      (0..1)
   A_logo  = logo alpha / 255                     (0..1)
   visible = 1 if the nearest face is a chest face, else 0
   alpha   = A_logo * visible * INK_OPACITY       (0..0.93)
   light   = chest_light output                   (0.43..1.93, mean ~1)
   I       = original frame pixel / 255            (0..1)
```

Why premultiplied:

- Multiplying `C_logo` by `alpha` **before** resizing and lighting keeps
  transparent pixels at exactly zero. If you resized straight RGB and alpha
  separately, the colour of fully transparent pixels (often black) would bleed
  into the edge during the box filter, producing a dark fringe.
- Lighting is applied to the premultiplied colour, so the transparent parts
  stay transparent regardless of `light`.

`INK_OPACITY = 0.93` leaves 7 % of the fabric visible through the print, so the
jersey texture and grain show and the logo does not read as a plastic sticker.
`aa_sigma = 1.6` blurs only the alpha, which softens the edge without blurring
the logo's interior.

`result = image.copy()` means `paint_logo` never mutates its input. The video
loop relies on this to paint several players sequentially, each on the output
of the previous one.

### 5.6 The occlusion mask, in code

```python
chest_face = np.zeros(len(faces), bool)
chest_face[table["face_ids"]] = True
visible = np.zeros_like(depth, bool)
has_face = face_id >= 0
visible[has_face] = chest_face[face_id[has_face]]
```

- `chest_face` is a `(36874,)` boolean lookup table: true for the 344 selected
  chest faces.
- `face_id` is `-1` where no triangle covered a pixel. Indexing
  `chest_face[face_id]` directly would turn `-1` into the **last** element
  (NumPy negative indexing), a classic silent bug. The explicit `has_face` mask
  prevents it.
- `visible` is therefore true only where the nearest triangle is a chest
  triangle. That is the occlusion test in one line.

### 5.7 Putting one person's paint pass in order

```text
1. optional: vertices += 0.008 * vertex_normals
2. project the chest vertices only -> bounding box + 60 px margin -> ROI
3. attributes = zeros(18439, 2); attributes[chest_vertex_ids] = chest_uv
4. rasterize the whole body at 2x inside the ROI
      -> depth (2h, 2w), face_id (2h, 2w), uv_map (2h, 2w, 2)
5. visible = (nearest face is a chest face)
6. sample the logo at uv_map -> rgba (2h, 2w, 4)
7. alpha = rgba.a * visible * 0.93
8. downsample alpha and premultiplied RGB to (h, w) with INTER_AREA
9. multiply premultiplied RGB by the illumination ROI
10. blur alpha with sigma 1.6
11. composite over the frame ROI
```

ROI details:

- `margin = 60` px around the projected chest vertices. The margin gives room
  for the blur and for border triangles whose vertices project outside the
  chest.
- All ROI bounds are clamped to the frame. If the chest is entirely outside,
  `x1 <= x0` or `y1 <= y0` and the function returns the input image unchanged.
- The ROI is computed at full resolution, then multiplied by `scale=2` for the
  rasterizer. `rasterize` wants `(x0, y0, x1, y1)` in its own (scaled) pixel
  units.

---

## 6. Video temporal stability

### 6.1 What the code does

**Nothing explicit.** Each frame runs detection, reconstruction, table
building and painting from scratch. There is no tracker, no Kalman filter, no
optical flow, no exponential smoothing of vertices, keypoints or UVs, and no
persistence of the table between frames.

What is reused:

- The YOLO weights and the SAM 3D Body estimator (loaded once).
- The MHR `faces` array (constant).
- Within a frame only: one chest table per facing, shared by all players of
  that facing.

### 6.2 Where jitter comes from

| Source | Effect |
|---|---|
| YOLO box jitter frame to frame | different crop -> slightly different mesh |
| Mesh regression noise | vertex positions move by a few mm to cm |
| Shoulder/hip keypoint noise | `e_x`, `e_y`, `size`, `centre` move -> logo scale and position move |
| Representative switch | if another player becomes the largest of a facing, the table changes |
| Facing sign flip near profile | front/back table swap; avoided by dropping profiles (`abs(facing) < 0.3`) |
| No tracking | errors are not averaged over time, so they are visible |

### 6.3 Why the profile rule exists

A player seen exactly side-on has `facing ≈ 0`. The sign of a noisy value near
zero flips randomly between frames, which would flip the selected surface
between the chest and the back, and flip the `u` mirror. The result is a logo
that jumps between front and back. `reconstruct` drops those players:

```python
if abs(person["frame"]["facing"]) < MIN_FACING_2D:
    continue
```

`MIN_FACING_2D = 0.3` is imported from `sam3d/detect.py`, but note that it is
applied to the **3D** `facing` from the MHR chest frame, not to the 2D
`facing_2d` computed from YOLO keypoints. The threshold is a shared constant,
not a shared quantity.

### 6.4 The deliberate trade-off

Temporal smoothing would reduce jitter but is out of scope (and would be a
different contribution). The report should present jitter as a property of the
per-frame method: the geometry is re-estimated independently every frame, so
the overlay is only as stable as the mesh estimator. That is also why the
`pkh` comparison is fair: both methods are per-frame, neither tracks.

---

# Part 2 — File-by-File, Snippet-by-Snippet Walkthrough

## 2.1 `sam3d/overlay_video.py` — entry point and video loop

**Single responsibility:** parse the two positional arguments, validate assets,
open the video, and run the four stages per frame.

**Inputs:** `sys.argv` (input path, output path), the video file, the logo, the
checkpoints.
**Outputs:** an `.mp4` file; exit code `0` on success, `1` on a missing asset or
missing CUDA; `2` from `argparse` on bad arguments.
**Connects to:** `sam3d.detect` (stage 1), `sam3d.mesh` (stage 2), `sam3d.chest`
(stages 3–4).

### 2.1.1 Import bootstrap

`overlay_video.py:21-33`:

```python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "sam-3d-body"))

import cv2
import numpy as np
import torch

from core.paths import DEFAULT_LOGO
from sam3d.chest import chest_light, chest_window, paint_logo
from sam3d.detect import MIN_FACING_2D, detect, load_yolo
from sam3d.mesh import CHECKPOINTS, body_mesh, chest_tables, load_estimator
```

Why it is written this way:

- Running `python sam3d/overlay_video.py` puts `/project/sam3d` (the script's
  directory) on `sys.path[0]`, **not** `/project`. Without the first insert,
  `import core...` and `import sam3d...` would fail.
- `third_party/sam-3d-body` is inserted at position 0 **after** the project
  root, so it ends up first. The repo has no `setup.py`; importing from source
  is the only way. Putting it first also shadows any stray `sam_3d_body`
  installed in `site-packages`.
- The imports come after the path manipulation on purpose. This violates the
  usual "imports at the top" style rule, but moving them up would break the
  script.
- `cv2`, `numpy`, `torch` are imported before the project modules. `torch` is
  used only for the CUDA availability check, but importing it here also
  guarantees a single shared torch before `sam_3d_body` is imported inside
  `mesh.load_estimator`.

### 2.1.2 `reconstruct` — one mesh per box

`overlay_video.py:36-62`:

```python
def reconstruct(estimator, faces, frame, boxes):
    """One MHR mesh per box; side-on players are dropped before painting.

    The boxes go in one at a time: batching several bodies costs more VRAM for
    the same speed, and a single call already peaks near the card's budget.
    A profile has no side to read, so its table would flip between front and
    back from frame to frame.
    """
    if not boxes:
        return []

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    people = []
    for box in boxes:
        # The estimator prints a debug line for every ndarray frame.
        with redirect_stdout(io.StringIO()):
            output = estimator.process_one_image(
                rgb,
                bboxes=box[None],
                inference_type="body",
            )[0]
        person = body_mesh(output, faces)
        if abs(person["frame"]["facing"]) < MIN_FACING_2D:
            continue
        person["area"] = float(np.prod(box[2:] - box[:2]))
        people.append(person)
    return people
```

What each part does:

- `if not boxes: return []` — avoids converting the frame and calling the model
  when nobody passed the gate. This is the common case for wide shots.
- `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` — the estimator expects RGB. It is
  done **once per frame**, not once per box. The library prints a warning
  ("Please make sure the input image is in RGB format") for every ndarray
  input; this conversion makes that warning truthful. Passing BGR would not
  break geometry, but the DINOv3 backbone would see swapped colour channels,
  which can degrade the mesh.
- `for box in boxes` — one call per person. Batching all boxes into one call
  (`bboxes=np.stack(boxes)`) would be faster but uses more VRAM; the comment
  says a single call already peaks near the card's budget. This is a deliberate
  speed-for-memory trade.
- `redirect_stdout(io.StringIO())` — the estimator prints
  `"####### Please make sure the input image is in RGB format"` on every call
  with an ndarray. Silencing it keeps the progress log readable. The context
  manager restores `sys.stdout` afterwards, even on an exception.
- `bboxes=box[None]` — shape `(1, 4)`. The estimator reshapes to `(-1, 4)`
  internally and returns a list with one dict; `[0]` takes it.
- `inference_type="body"` — body decoder only. The `"full"` mode would also run
  hand decoders and return extra hand boxes, which this project never uses.
  `"body"` still produces a full-body mesh, including hands as part of the MHR
  topology.
- `body_mesh(output, faces)` — converts the raw output dict into the record
  described in §2.3.
- The `facing` gate is applied **before** the expensive table/paint work. A
  profile player contributes nothing.
- `person["area"]` — box area in px², used by `chest_tables` to pick the
  representative. `box` is `(4,)`; `box[2:] - box[:2]` is `(w, h)`; `np.prod`
  multiplies them. A float is stored, so `max` comparisons work.

Edge cases:

- An empty `frame` or a non-3-channel frame is not checked here; `cv2` will
  raise.
- If the estimator returns `[]` (it does when `len(boxes) == 0`, but that is
  already guarded), `[0]` would raise `IndexError`. Guarded by `if not boxes`.
- `box` may be float32; `box[None]` keeps that. The library casts to tensors
  later.
- The estimator keeps internal state (`self.batch`, `self.image_embeddings`)
  and calls `torch.cuda.empty_cache()` at the start of each call. Running one
  person at a time therefore also means the DINOv3 backbone is re-run per
  person; that is a real cost, accepted for memory safety.

### 2.1.3 `render` — one light field, then paint everyone

`overlay_video.py:65-90`:

```python
def render(frame, people, faces, logo):
    """Paint the logo on every player and return the frame."""
    if not people:
        return frame

    tables = chest_tables(people, faces)
    chest_mask = np.zeros(frame.shape[:2], bool)
    for person in people:
        window = chest_window(
            person["frame"], person["focal"], frame.shape[:2], person["cam_t"]
        )
        chest_mask[window] = True
    light = chest_light(frame, chest_mask)

    for person, table in zip(people, tables):
        frame = paint_logo(
            frame,
            person["vertices_cam"],
            faces,
            table,
            person["focal"],
            logo,
            vertex_normals=person["vertex_normals"],
            illumination=light,
        )
    return frame
```

Why this order:

1. `chest_tables` is called **once** for the whole frame, so the front/back
   table cache is shared by all people.
2. The illumination mask is the union of all chest windows, and the light field
   is computed from `frame` **before** any logo is painted. If it were computed
   after the first player, the first logo would contaminate the brightness
   used for the second. This is a subtle but important ordering decision.
3. `paint_logo` returns a new image each time (`image.copy()`), and `frame` is
   rebound, so the second player is composited over the first player's logo.
   Players can overlap; the later one wins, which is acceptable because they
   are painted in YOLO order (no depth ordering between people).
4. `zip(people, tables)` is aligned because `chest_tables` appends one table per
   person in order.

Edge cases:

- No people: returns the input object unchanged (no copy).
- A window can be empty (chest off-frame); `chest_mask[empty_slice] = True`
  is a no-op.
- If the mask is empty, `illumination_field` skips the normalisation
  (`if inside.any()`) and returns the clipped blurred brightness without a mean
  of 1. A logo painted with that field would be oddly bright, but if the mask
  is empty there is probably nothing to paint. In practice the window contains
  the chest, so the mask is never empty.
- `light` is full-frame `(H, W)`, so `paint_logo`'s ROI indexing is always
  valid.
- The notation `person["focal"]` is a float; passing it as `focal` is correct.
  `chest_window` needs `cam_t` because the frame's centre is body-local.

### 2.1.4 Argument parsing

`overlay_video.py:93-107`:

```python
def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", type=Path, help="Input video file")
    parser.add_argument("output", type=Path, help="Output MP4 video file")
    args = parser.parse_args()

    args.input = args.input.expanduser().resolve()
    if not args.input.is_file():
        parser.error(f"Input video does not exist: {args.input}")
    args.output = args.output.expanduser().resolve()
    if args.output == args.input:
        parser.error("Output must differ from the input video")
    return args
```

- Exactly **two positional arguments**, matching the project-wide CLI rule.
- `RawDescriptionHelpFormatter` keeps the docstring's line breaks (and its long
  example URL) intact in `--help`.
- `expanduser().resolve()` accepts `~/...` and makes the paths absolute, so the
  printed messages and the output directory are unambiguous.
- `parser.error` exits with status 2, which distinguishes usage errors from the
  `1` returned for missing assets/CUDA.
- Overwriting an existing output is allowed; writing over the input is not.
- No flags, no `--logo`, no `--fps`: the logo and the writer settings are
  hard-coded by design.

### 2.1.5 `main` — validation, writer, loop

`overlay_video.py:110-127`:

```python
def main() -> int:
    args = parse_args()

    assets = (DEFAULT_LOGO, *CHECKPOINTS)
    missing = [str(path) for path in assets if not path.is_file()]
    if missing:
        print("Missing " + ", ".join(missing) + "; run ./install_sam3d.sh", flush=True)
        return 1
    if not torch.cuda.is_available():
        print("SAM 3D Body's estimator requires CUDA.", flush=True)
        return 1

    logo = cv2.imread(str(DEFAULT_LOGO), cv2.IMREAD_UNCHANGED)
    if logo is None:
        print(f"Cannot read logo: {DEFAULT_LOGO}", flush=True)
        return 1
```

- Checks the logo and all three checkpoints **before** loading anything. This is
  fail-fast: a missing 2 GB checkpoint should not be discovered after YOLO has
  loaded.
- `CHECKPOINTS` is the tuple from `mesh.py`: `model.ckpt`,
  `assets/mhr_model.pt`, `model_config.yaml`.
- The CUDA check exists because `load_estimator` hard-codes `device="cuda"`.
  Without this check the failure would be a long torch traceback.
- `IMREAD_UNCHANGED` is essential: it preserves the alpha channel. With the
  default `IMREAD_COLOR` the logo would be `(512, 512, 3)` and
  `rgba[..., 3]` in `paint_logo` would silently mean the red/blue channel.
- Every message uses `flush=True` so progress appears immediately in a pipe or
  notebook.

`overlay_video.py:127-160`:

```python
    cap = cv2.VideoCapture(str(args.input))
    writer = None
    count = 0
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {args.input}")
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Video contains no readable frames")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0
            print("Input FPS unavailable; output will use 30 FPS.", flush=True)
        height, width = frame.shape[:2]
        print(
            f"Input: {args.input}\nLogo: {DEFAULT_LOGO}\n"
            f"Source: {width}x{height}, {fps:.2f} FPS",
            flush=True,
        )

        yolo = load_yolo()
        estimator, faces = load_estimator()
        print("Processing every frame. Ctrl+C to stop.", flush=True)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(args.output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Cannot create output video: {args.output}")
```

- `writer = None` before the `try` makes the `finally` safe even if
  `VideoCapture` construction or the first read fails.
- The first frame is read **before** the loop. It provides `width`, `height`
  and a validity check, and it is then processed by the loop body. The loop
  reads the next frame at the bottom, so no frame is skipped.
- `CAP_PROP_FPS` can return 0 or NaN for broken containers; the fallback is
  30.0. Writing at 30 FPS when the source is unknown is the least surprising
  choice.
- `height, width = frame.shape[:2]` — note the order. `VideoWriter` wants
  `(width, height)`, i.e. the reverse.
- The writer is created **after** the models load, so a failed model load does
  not leave a zero-byte output file. It is also created after the output
  parent directory exists.
- `mp4v` is MPEG-4 Part 2. It is widely readable without extra codecs. Audio is
  not copied; the output is video-only.
- The output size is the source size; there is no resize.

`overlay_video.py:161-179`:

```python
        while True:
            people = reconstruct(estimator, faces, frame, detect(yolo, frame))
            writer.write(render(frame, people, faces, logo))
            count += 1
            if count % 30 == 0:
                print(f"Frame {count} | painted {len(people)}", flush=True)
            ok, frame = cap.read()
            if not ok:
                break
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        print(f"Processed {count} frames.", flush=True)
        if count:
            print(f"Saved: {args.output}", flush=True)
    return 0
```

- The pipeline is a single expression: `detect` -> `reconstruct` -> `render`.
  Reading it left to right is the whole per-frame algorithm.
- `writer.write(render(...))` writes the **returned** frame. The local `frame`
  is not rebound, so the next `cap.read()` overwrites the original frame
  buffer. `render` itself returns a copy when it paints, so nothing is aliased.
- `count` increments after a successful write, so it equals the number of
  written frames.
- The progress line reports `len(people)`, i.e. how many players got a mesh
  (after the profile drop), not how many were detected.
- A `RuntimeError` from inside the loop is **not** caught. The `finally` still
  releases the capture/writer and prints the summary, then the exception
  propagates with a traceback. That is intentional: a hard failure should be
  visible, not silently turned into a short video.
- `KeyboardInterrupt` is caught, the partial video is released, and the process
  returns `0`. The output up to the last written frame is playable.
- `if count:` avoids printing a "Saved" line for an empty output.

TODO: the overlay_video.py still has a messy stdout I would like it cleaner.

---

## 2.2 `sam3d/detect.py` — YOLO-Pose and the pose gate

**Single responsibility:** load YOLO-Pose, run it on a BGR frame, and decide
which detections have a usable torso.

**Inputs:** a BGR frame `(H, W, 3)` uint8.
**Outputs:** a list of `(4,)` float32 boxes `[x1, y1, x2, y2]` in original
image pixels.
**Connects to:** `reconstruct` in `overlay_video.py`, which feeds each box to
SAM 3D Body.

### 2.2.1 Constants and skeleton mapping

`detect.py:15-28`:

```python
from core.paths import model_path

YOLO_MODEL = "yolo26n-pose.pt"
YOLO_CONF = 0.25

# Gate thresholds, as fractions of the frame.
MIN_TORSO_CONF = 0.5
MIN_SHOULDER = 0.04
MIN_FACING_2D = 0.3

# YOLO gives COCO-17 keypoints; SAM 3D Body uses MHR-70.
COCO_SHOULDERS = (5, 6)
COCO_HIPS = (11, 12)
TORSO = COCO_SHOULDERS + COCO_HIPS
```

- `model_path` resolves a bare filename to `models/yolo26n-pose.pt`; Ultralytics
  downloads it there if missing.
- `YOLO_CONF = 0.25` is the **person detection** confidence, applied inside
  `yolo.predict`. Keypoint confidences are checked separately.
- `MIN_TORSO_CONF = 0.5`: all four torso keypoints must have confidence ≥ 0.5.
- `MIN_SHOULDER = 0.04`: shoulder width in pixels must be ≥ 4 % of frame width.
  At 1920 px that is 76.8 px. This rejects tiny background figures whose pose
  would be meaningless.
- `MIN_FACING_2D = 0.3`: declared here, used by the video on the **3D** facing.
  The 2D version of the check is currently commented out in `gate`.
- `TORSO = (5, 6, 11, 12)` is a tuple of COCO indices: left shoulder, right
  shoulder, left hip, right hip.

### 2.2.2 Loading

`detect.py:31-33`:

```python
def load_yolo():
    """The pose model. Importing this module does not load any weights."""
    return YOLO(model_path(YOLO_MODEL))
```

- `ultralytics.YOLO` is imported at module import, but weights are loaded only
  when `load_yolo()` is called. `--help` and argument errors therefore stay
  fast: `parse_args` runs before `load_yolo`.
- The model is not moved to a device explicitly; Ultralytics picks CUDA when
  available. `predict` runs at the default inference size (640) because no
  `imgsz` is passed. That is a deliberate default, and it differs from `pkh`,
  which uses 320. More on this in the limitations.

### 2.2.3 The 2D facing test

`detect.py:36-41`:

```python
def facing_2d(shoulders, hips):
    """+1 = front, -1 = back, ~0 = profile (subject's left shoulder on image right)."""
    across = shoulders[0] - shoulders[1]
    down = hips.mean(axis=0) - shoulders.mean(axis=0)
    cross = across[0] * down[1] - across[1] * down[0]
    return float(cross / (np.linalg.norm(across) * np.linalg.norm(down) + 1e-9))
```

Geometry:

```text
 across = left_shoulder - right_shoulder        (2D vector, image pixels)
 down   = mean(hips) - mean(shoulders)          (2D vector, image pixels)
 cross  = across_x * down_y - across_y * down_x   (z-component of 2D cross)
 value  = cross / (|across| * |down|)             (sine of the angle)
```

For a front view, the subject's anatomical left shoulder appears on the image
right, so `across ≈ (+1, 0)`; `down ≈ (0, +1)` (down the image); the cross is
positive. For a back view it is negative. For a profile, `across` is
near-vertical, so the cross is near zero.

The `+1e-9` in the denominator guards against zero-length vectors (degenerate
keypoints). The result is dimensionless and in `[-1, 1]`.

This function is used by the notebook for display, and its value is part of the
gate's return. The video does **not** use it to decide anything; the 3D
`facing` from the mesh is used instead. Both measure the same physical thing
from different sources.

### 2.2.4 The gate

`detect.py:44-60`:

```python
def gate(keypoints, confidence, width):
    """The checks that depend on the pose, not on where the frame ends.

    Returns the pass/fail dict plus ``facing`` and the shoulder width in pixels,
    which the notebook prints for every detection.
    """
    torso = keypoints[list(TORSO)]
    facing = facing_2d(torso[:2], torso[2:])
    left, right = keypoints[list(COCO_SHOULDERS)]
    shoulder_px = float(np.linalg.norm(left - right))
    checks = {
        "torso": float(confidence[list(TORSO)].min()) >= MIN_TORSO_CONF,
        "shoulders": shoulder_px >= MIN_SHOULDER * width,
    }
    # Comment the next line out to paint back-facing players too, as pkh does.
    # checks["front"] = facing >= MIN_FACING_2D
    return checks, facing, shoulder_px
```

- `keypoints` is `(17, 2)` float32 pixels, `confidence` is `(17,)`.
- `torso[:2]` are the shoulders, `torso[2:]` the hips, in the order defined by
  `TORSO`.
- `checks["torso"]` is the **minimum** confidence over the four joints, so a
  single unreliable hip fails the whole detection.
- `checks["shoulders"]` uses the pixel distance between the two shoulder
  keypoints, not the box width. A person facing away with a narrow projected
  shoulder line can fail even with a large box.
- The `front` check is **commented out**, which is the single marked switch in
  the whole project. With it active, `facing >= 0.3` would drop back views.
  Commenting it lets the video (and the notebook) accept back-facing players,
  matching `pkh`. The project decision was to paint backs too, with the `u`
  mirror described in Part 1 §3.5.
- Because the line is commented, `checks` has exactly two keys. The notebook's
  annotation code iterates `checks`, so it automatically shows only the active
  checks.

### 2.2.5 The video's gate

`detect.py:63-69`:

```python
def passes_gate(keypoints, confidence, width, height):
    """The video's gate: the torso is in frame and every pose check passes."""
    torso = keypoints[list(TORSO)]
    checks, _, _ = gate(keypoints, confidence, width)
    return bool(
        np.all(torso > 0) and np.all(torso < [width, height]) and all(checks.values())
    )
```

- The extra check, relative to `gate`, is that all four torso keypoints lie
  strictly inside the frame. A broadcast close-up often crops the head or the
  feet, and the notebook's stronger "whole box inside" rule would drop the
  subject in those frames. Requiring only the torso keeps close-ups.
- `np.all(torso > 0)` also treats a keypoint stored as `(0, 0)` as missing.
  Ultralytics fills undetected keypoints with zeros, so this is the intended
  semantic. A genuine keypoint exactly on the image border would also be
  rejected; the probability is negligible and the cost is one frame.
- `all(checks.values())` is the torso-confidence and shoulder-width test.
- Returning a Python `bool` (not `np.bool_`) keeps callers simple.

### 2.2.6 Detection

`detect.py:72-81`:

```python
def detect(yolo, frame):
    """The boxes of the players that pass the pose gate in one frame."""
    result = yolo.predict(frame, conf=YOLO_CONF, verbose=False)[0]
    height, width = frame.shape[:2]
    found = zip(
        result.boxes.xyxy.cpu().numpy(),
        result.keypoints.xy.cpu().numpy(),
        result.keypoints.conf.cpu().numpy(),
    )
    return [box for box, xy, conf in found if passes_gate(xy, conf, width, height)]
```

- `predict` returns a list of `Results`, one per image; `[0]` takes this frame.
- `.cpu().numpy()` moves tensors to host arrays. Shapes: boxes `(N, 4)`,
  keypoints `(N, 17, 2)`, confidences `(N, 17)`.
- `zip` aligns the three arrays by person. If there are no detections, all
  three have length 0 and the comprehension returns `[]`.
- `result.keypoints.xy` are in **original image pixels**; Ultralytics maps them
  back from the letterboxed inference resolution.
- The function returns boxes only. Keypoints and confidences are discarded
  after gating; SAM 3D Body re-estimates its own 3D keypoints, and the 2D
  facing value is not needed downstream.
- `verbose=False` suppresses Ultralytics' per-frame log.
- Because `imgsz` is not set, inference runs at 640. Smaller players can be
  detected here that a 320 run would miss (and vice versa). This is the
  documented reason `sam3d` sometimes paints background people that `pkh` does
  not.

---

## 2.3 `sam3d/mesh.py` — SAM 3D Body loading and the per-person record

**Single responsibility:** load the estimator once, convert one raw output into
the arrays the chest pass reads, and build/cache the chest tables per facing.

**Inputs:** a checkpoint directory; one `process_one_image` output dict; a face
array; a list of person records.
**Outputs:** `(estimator, faces)`; a person dict; a list of tables.
**Connects to:** `overlay_video.reconstruct` / `render`, and `sam3d.chest`.

### 2.3.1 Paths and checkpoints

`mesh.py:10-18`:

```python
from core.paths import MODELS_DIR
from sam3d.chest import chest_frame, chest_uv_table, normals

SAM3D_DIR = MODELS_DIR / "sam-3d-body-dinov3"
CHECKPOINTS = (
    SAM3D_DIR / "model.ckpt",
    SAM3D_DIR / "assets/mhr_model.pt",
    SAM3D_DIR / "model_config.yaml",
)
```

- `MODELS_DIR` is anchored to the project root by `core.paths`, so changing the
  working directory cannot trigger a re-download.
- `CHECKPOINTS` is only used by `overlay_video.main` for an existence check. It
  is also the list the installer populates.
- `model_config.yaml` sits next to `model.ckpt`; `load_sam_3d_body` reads it
  from the checkpoint's directory.

### 2.3.2 Loading

`mesh.py:21-31`:

```python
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
```

Why the import is inside the function:

- Importing `sam3d.mesh` should not import torch, load a 2 GB checkpoint, or
  require CUDA. `--help` and argument errors stay fast, and the notebook can
  import the module before deciding to run.
- The `third_party/sam-3d-body` path is already on `sys.path` from the entry
  point (or the notebook's first cell). The import resolves there.

What happens inside:

- `load_sam_3d_body` loads `model.ckpt`, reads `model_config.yaml`, builds the
  DINOv3 backbone and the MHR head, and moves everything to CUDA. It prints
  progress and a state-dict mismatch warning (the listed keys are buffers that
  the separate MHR asset supplies at runtime, plus optional hand/face modules;
  inference still works).
- `device="cuda"` is hard-coded, which is why every caller checks
  `torch.cuda.is_available()` first.
- `SAM3DBodyEstimator` wraps the model, sets up the crop/affine transform, and
  exposes `self.faces` from `model.head_pose.faces`.
- `np.asarray(estimator.faces).astype(np.int64)` gives the shared `(36874, 3)`
  face array. `int64` is used because it is a safe index type for NumPy arrays;
  the source is `int32`.
- The face array is **shared** by every person. It is never recomputed and
  never copied per person.

Memory: the model uses about 3.5 GB of VRAM. One estimator is loaded per
process; the notebook and the video each load one.

The network in one sentence, for context: each box is padded by 1.25, cropped
and affine-warped to a 512×512 input, passed through a DINOv3 ViT-H/16+
backbone and a 6-layer SAM-style decoder, and MHR/camera heads regress the body
parameters, the 18 439 vertices and `cam_t`. `model_config.yaml` records those
choices. The project never touches any of it; only the output dict matters.

### 2.3.3 The per-person record

`mesh.py:34-48`:

```python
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
```

Field by field:

| Key | Shape / type | Space | Used by |
|---|---|---|---|
| `vertices` | `(18439, 3)` float64 | body-local, m | `chest_tables` (UV construction) |
| `vertices_cam` | `(18439, 3)` float64 | camera, m | `paint_logo` (projection) |
| `vertex_normals` | `(18439, 3)` float64 | camera (directions) | `paint_logo` (8 mm lift) |
| `face_normals` | `(36874, 3)` float64 | camera (directions) | `chest_uv_table` (front filter) |
| `focal` | float | px | projection, `chest_window` |
| `keypoints_3d` | `(70, 3)` float32 | body-local, m | `chest_uv_table` (arm filter) |
| `cam_t` | `(3,)` float32 | m | `chest_window` (translate centre) |
| `frame` | dict of `(3,)` and floats | body-local axes | `chest_uv_table`, `chest_window` |

Notes:

- `pred_vertices` arrives as float32 NumPy; the cast to float64 is for the
  geometry (cross products, normals, barycentric weights). Cost is a few MB and
  it avoids precision artefacts in the normals.
- `vertices_cam = vertices + cam_t` broadcasts `(18439, 3) + (3,)`. The result
  is float64 because `vertices` is float64.
- Normals are computed **once** per person and reused for the lift and the
  selection. The estimator does not return normals; see §2.4.2.
- `frame` is built here, once, from the 3D keypoints. `chest_uv_table` accepts
  it as an argument to avoid recomputing it.
- `pred_keypoints_3d` stays float32; distances in the arm filter are in metres
  and float32 is plenty.
- The record deliberately contains no `pred_keypoints_2d`. The model's 2D
  projection is available (`output["pred_keypoints_2d"]`), but this pipeline
  projects vertices itself with `chest.project`, so the model's 2D array is not
  needed. Keeping one projection implementation avoids two possible sources of
  disagreement.

### 2.3.4 Per-facing table cache

`mesh.py:51-79`:

```python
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
```

- `side` is a Python `bool`: `True` for front (`facing > 0`), `False` for back.
  It is the dict key.
- `build(side)` filters the group with the same expression, so the current
  person is always in the group. `max` is therefore never called on an empty
  sequence.
- `max(..., key=lambda p: p["area"])` picks the largest box of that facing. The
  broadcast subject is normally the largest player, so the subject's own table
  is used for the subject.
- `chest_uv_table` is called with the representative's local vertices,
  face normals, keypoints and precomputed frame. All four are consistent.
- `built` is created per call, so the cache lives for one frame. `tables` has
  exactly `len(people)` entries, aligned with `people`.
- Front and back tables are separate because the filter `face_normal · n > 0.2`
  picks opposite surfaces. A single table would paint either the chest or the
  back, never both.
- The function does not verify that `area` exists; `reconstruct` always adds
  it. The notebook adds it too. A missing key would raise `KeyError`, which is
  the desired loud failure.

---

## 2.4 `sam3d/chest.py` — geometry, rasterization, painting

**Single responsibility:** everything that turns a mesh plus a logo into
pixels. No YOLO, no video, no model loading.

**Inputs:** vertices, faces, normals, keypoints, a chest table, a focal length,
a BGRA logo, an optional illumination field.
**Outputs:** a composited BGR image; a rendered UV map in the notebook.
**Connects to:** `mesh.py` (record building) and `overlay_video.py` (painting).

The module has six core functions plus three public helpers (and a few private
utilities such as `_unit` and `_segment_distance`):

| Function | Purpose |
|---|---|
| `project` | pinhole 3D -> 2D |
| `normals` | face and vertex normals from vertices + faces |
| `rasterize` | z-buffer + optional per-vertex attribute interpolation |
| `chest_frame` | chest coordinate system from keypoints |
| `chest_uv_table` | select chest triangles, assign canonical UVs |
| `paint_logo` | sample the logo through the UV map and composite |
| `square_window` | square crop around 2D points |
| `chest_window` | crop around a projected chest patch |
| `chest_light` | brightness multiplier for shading |

### 2.4.1 Constants

`chest.py:28-42`:

```python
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
```

Why these values:

- `CHEST_CENTRE = 0.32`: the patch centre is 32 % of the way from the shoulder
  midpoint to the hip midpoint. For a standing adult that lands on the sternum,
  slightly above the jersey's main sponsor area. It is a fraction of the torso,
  not a pixel offset, so it scales with the player.
- `CHEST_SIZE = 0.55`: the patch side is 55 % of the shoulder width. Shoulder
  width is a stable body measure, so the logo scales with the person. `pkh`
  uses 0.45 as its `LOGO_WIDTH_FRACTION` (a different definition), and the
  observed `sam3d` print is about 1.9× larger in area for a similar player.
  Treat that as a documented finding; the two constants are not directly
  comparable.
- `CHEST_FACING = 0.2`: a face is "front" if its normal agrees with the chest
  normal by at least 0.2 (about 78°). Lower values pull in side triangles;
  higher values shrink the patch at the edges.
- `SKIN_OFFSET = 0.008` m: 8 mm, enough to beat z-fighting on a mesh whose
  vertices are accurate to a few mm, small enough not to look detached.
- `INK_OPACITY = 0.93`: 7 % of the underlying fabric shows through.
- `WRINKLE = 3.0`: strong fold displacement; a look parameter.
- `CHEST_MARGIN = 1.4`: the illumination window is 1.4× the projected patch's
  larger extent.

### 2.4.2 Normals

`chest.py:96-107`:

```python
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
```

Math:

- `a, b, c` are `(F, 3)` arrays: the three corners of every triangle.
- `(b - a) × (c - a)` is a vector perpendicular to the triangle. Its magnitude
  is `2 × area`, and its direction follows the winding order (right-hand rule).
- Summing these raw cross products at each vertex gives a **vertex normal
  weighted by triangle area**: large triangles influence the vertex more than
  small ones. This is a standard, robust choice.
- `np.add.at` is required because a vertex is shared by many faces; plain
  fancy-index addition (`vertex_normals[faces[:, 0]] += ...`) buffers the
  updates per unique index, so duplicate contributions from the same vertex are
  applied only once. `np.add.at` applies every contribution.
- `_unit` divides by the length with a `1e-12` floor, so a degenerate normal
  (zero-length) becomes zero instead of NaN.
- The return order is `(vertex_normals, face_normals)`, both `(N, 3)` and
  `(F, 3)`, unit length.

Sign convention: the direction depends on the winding of `F`. MHR's winding is
outward, which is why `face_normals · n > 0` selects the surface facing the
camera. If the winding were reversed, the logo would appear on the far side. A
quick empirical check is that the notebook paints the visible chest, not the
back.

Why area weighting matters: the vertex normal is used to lift the surface by
8 mm. A uniform average would be dominated by tiny, noisy triangles near
creases; area weighting is smoother.

### 2.4.3 Rasterizer setup

TODO: do I need ROI at all, I would remove it.

`chest.py:110-145`:

```python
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
```

Key details:

- `roi` is `(x0, y0, x1, y1)` in the same pixel units as `width`/`height`. The
  caller passes scaled coordinates when supersampling.
- The ROI is clamped to the image; `shape` is the ROI's `(height, width)`.
- `depth` is `+inf` everywhere, `face_id` is `-1`, `attribute` is zeros.
- `pixels, z = project(vertices, focal, width, height)` projects **all**
  vertices, not just the ROI's. `corners = pixels[faces]` is `(F, 3, 2)`.
- `near` uses the true `z` from `project` (not the clamped depth), so faces
  behind the camera are dropped.
- The four overlap tests use `corners[..., 0]` (x) and `corners[..., 1]` (y),
  with `max`/`min` along the three corners. A face is kept if its bounding box
  intersects the ROI at all.
- `np.nonzero(...)[0]` returns the global face indices, in ascending order.
- In the notebook's full-frame visualization `roi=None`, so almost all 36 874
  faces are candidates and the Python loop is slow (seconds). In the chest pass
  the ROI reduces it to a few hundred.

### 2.4.4 Rasterizer loop

The loop is quoted in §4.3. Additional line-by-line notes:

- `a, b, c = faces[index]` — three **vertex indices**, not coordinates.
- `za, zb, zc = z[a], z[b], z[c]` — camera-space depths in metres.
- `triangle = pixels[[a, b, c]] - [x0, y0]` — the three projected corners,
  translated into ROI coordinates. The subtraction is broadcast over `(3, 2)`.
- `bx0 … by1` — the triangle's bounding box, expanded by one pixel
  (`ceil(...) + 1`) and clipped to the ROI. If the clip empties it, skip.
- `mask` is a local `uint8` image the size of the bounding box.
  `cv2.fillConvexPoly` fills the triangle with 1s. `np.nonzero(mask)` gives the
  local pixel coordinates.
- `px = xx + bx0 + 0.5` — pixel centres, back in ROI coordinates. The `+0.5` is
  the standard pixel-centre convention.
- The barycentric weights use `triangle` (already translated into ROI
  coordinates) and the pixel centres `px, py` (also ROI coordinates), so the
  two are consistent.
- `denominator` is the signed twice-area. `abs(...) < 1e-9` catches degenerate
  triangles. In exact arithmetic a degenerate triangle has zero area; in
  float, near-zero.
- `inside` allows `-0.05` on each weight, i.e. a small dilation.
- `pixel_z` is the barycentric blend of the three corner depths.
- `gy, gx = yy + by0, xx + bx0` — ROI-local pixel indices (row, column).
- `closer = inside & (pixel_z < depth[gy, gx])` — the z-test. It reads the
  current depth at those pixels and compares elementwise.
- Only `closer` pixels are written, so a farther triangle never overwrites a
  nearer one. `face_id` stores the global face index for later lookup, not the
  ROI face index; `chest_face` is indexed by global face index.
- The attribute update uses `wa[closer, None] * attributes[a]`: `(n, 1) * (K,)`
  broadcasts to `(n, K)`, summed over the three corners.
- The function returns `(depth, face_id, attribute)`. `attribute` is `None` if
  it was not requested.

Why a Python loop: writing a vectorized rasterizer in NumPy would allocate
per-triangle arrays and be slower for the few hundred candidates in a chest
crop. The loop is over triangles, but each iteration does a handful of small
NumPy operations. OpenCV's `fillConvexPoly` does the scan conversion in C++.

### 2.4.5 Chest frame

Quoted and analysed in Part 1 §3.3–3.5. Implementation notes:

- `keypoints[list(SHOULDERS)]` returns `(2, 3)`; unpacking gives two `(3,)`
  vectors.
- `_unit_vector` uses `max(float(norm), 1e-12)` so a zero vector stays zero
  instead of dividing by zero.
- `ey - (ey @ ex) * ex` is Gram–Schmidt. `@` on two `(3,)` vectors is the dot
  product.
- `np.cross(ex, ey)` is the right-handed normal.
- `facing = float(normal[2])` extracts the z-component **before** the flip.
- The flip is applied only when `facing > 0` (front view), as derived in
  Part 1 §3.4.
- `shoulder_width` is the Euclidean distance between the two shoulder
  keypoints, in metres.
- `size = size_fraction * width` — the patch side in metres.
- `center = shoulder_mid + center_fraction * (hip_mid - shoulder_mid)` — a
  point on the shoulder-to-hip line, not on the body surface. The UV frame is a
  tangent-plane approximation; the mesh itself provides the actual surface when
  rasterized.
- Returned vectors are shared references to NumPy arrays, not copies. Callers
  do not mutate them.

### 2.4.6 Chest UV table

Quoted and analysed in Part 1 §3.6–3.7. Additional notes:

- `frame = chest_frame(keypoints) if frame is None else frame` — the caller can
  pass a precomputed frame; `mesh.chest_tables` does, to avoid recomputing it.
- `relative = vertices - frame["center"]` — `(N, 3) - (3,)`.
- `relative @ frame["ex"]` — `(N, 3) @ (3,)` gives `(N,)`.
- `np.stack([...], axis=1)` builds `(N, 2)`.
- `triangle_uv = uv[faces]` — `(F, 3, 2)`.
- `triangle_uv.max(axis=1)` and `.min(axis=1)` are `(F, 2)` (uv extremes per
  triangle). `np.all(..., axis=1)` requires **both** u and v to overlap.
- `face_normals @ frame["normal"]` — `(F, 3) @ (3,)` gives `(F,)`.
- `np.stack([...], axis=0)` of six `(N,)` distances gives `(6, N)`; `np.min(...,
  axis=0)` gives `(N,)`. The `min` is the distance to the nearest arm bone.
- `arm_distance[faces]` is `(F, 3)`; `.max(axis=1)` is `(F,)`, and `< 0.06`
  flags triangles whose **every** vertex is within 6 cm of an arm.
- `selected` is `(T,)` global face indices, `int32`.
- `triangles = faces[selected]` is `(T, 3)` int32.
- `vertex_ids = np.unique(triangles)` is `(V,)` int32, sorted.
- `uv[vertex_ids]` is `(V, 2)`; cast to float32 for the rasterizer.
- `face_ids` is the same `selected`, kept so `paint_logo` can build the
  boolean lookup.

### 2.4.7 Chest light

`chest.py:295-302`:

```python
def chest_light(image, mask):
    """The shading multiplier for a chest: coarse brightness plus a fine field.

    The coarse field carries the scene lighting, the ``sigma=6`` field is mixed
    in with a 0.4 power so the jersey folds also darken and lighten the print.
    """
    light = illumination_field(image, mask)
    return light * illumination_field(image, mask, sigma=6.0) ** 0.4
```

- Two calls to `illumination_field`, as documented in the docstring. The cost
  is two grayscale conversions and two blurs per frame over the full image.
  That is small compared with a 3.3 s/frame model call.
- The first call uses the default `sigma=25`; the second uses `sigma=6`.
- `** 0.4` compresses the fine field's range.
- The product is **not** clipped again after multiplication. The coarse factor
  is in `[0.55, 1.6]`; the fine factor after `** 0.4` is in
  `[0.55^0.4, 1.6^0.4] = [0.787, 1.207]`. The product is therefore in
  `[0.433, 1.931]`. A value above 1 brightens the logo; below 1 darkens it.
- The output is `(H, W)` float32.

### 2.4.8 Painting

`chest.py:305-397` is quoted in pieces across §4 and §5. The full control flow:

```python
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
    ...
```

Notes on the setup:

- `image` is `(H, W, 3)` uint8 BGR. `height, width = image.shape[:2]` — note the
  order. A grayscale or 2-channel image would break the final composite; the
  pipeline always passes BGR.
- `vertices` is expected in **camera space** (`vertices_cam`). The caller is
  responsible for that; the function does not translate.
- `vertex_normals` is optional. Without it, no lift is applied. The notebook and
  the video both pass it.
- `vertex_ids` and `uv` are the chest subset only. The projection for the ROI
  is computed from those vertices, so the ROI tightly bounds the chest patch
  (plus 60 px).
- `margin = 60` is in full-resolution pixels, independent of supersampling.
- The early return handles a chest entirely outside the frame.

Then:

```python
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
```

- `attributes` is **full-size** `(18439, 2)` because `rasterize` indexes it by
  global vertex index. Only the chest vertices get non-zero UVs.
- `focal * scale`, `width * scale`, `height * scale` — a uniform 2× camera.
- `roi` is the same 2× scaling.
- The returned `uv_map` is `(2h, 2w, 2)`; `depth` and `face_id` are
  `(2h, 2w)`.

Then the visibility mask and the texture sample, as quoted in §5.1 and §5.6.
Finally the downsample/composite, as quoted in §5.5.

Edge cases and assumptions:

- The logo must be 4-channel BGRA. A 3-channel logo would make `rgba[..., 3]`
  index past the last channel and raise. `cv2.IMREAD_UNCHANGED` on the bundled
  PNG guarantees 4 channels; a replacement asset must too.
- `logo` must be uint8; `logo.astype(np.float32) / 255.0` assumes `[0, 255]`.
- `illumination`, if given, must at least cover `[y0:y1, x0:x1]` and be
  `(H, W)` float32. The video passes a full-frame field; the notebook does too.
- `cv2.remap` supports at most 4 channels, which matches the BGRA logo.
- `map_x`/`map_y` are `(2h, 2w)` float32; `cv2.remap` requires `map1` and
  `map2` to have the same shape as the destination (here `(2h, 2w)`), which
  they do because `uv_map` is the destination shape. The `cv2.resize(gx,
  uv_map.shape[1::-1])` call resizes the gradient to that shape; `shape[1::-1]`
  is `(width, height)`, which is what `cv2.resize` expects.
- The resize target `(x1-x0, y1-y0)` is exactly the ROI size, and the
  rasterized images are exactly `scale` times that size (the ROI passed to
  `rasterize` was computed from the already-clamped bounds). The downscale is
  therefore an exact 2:1 box filter.
- `region = result[y0:y1, x0:x1].astype(np.float32)` copies the ROI; the
  assignment writes back into `result`. The rest of the frame is untouched.
- `np.clip(..., 0, 255).astype(np.uint8)` — the clip is essential because
  `premultiplied * 255 * light` can exceed 255 when `light > 1`.
- The alpha blur can spread alpha slightly outside the geometric edge; the
  margin of 60 px ensures the ROI contains that spread.

### 2.4.9 The crop helpers

`chest.py:58-65`, `68-85`:

```python
def square_window(points, margin, shape):
    """(rows, cols) square around 2D points, sized from their larger extent."""
    height, width = shape
    center = points.mean(axis=0)
    half = margin * float(np.ptp(points, axis=0).max())
    y0, y1 = int(max(0, center[1] - half)), int(min(height, center[1] + half))
    x0, x1 = int(max(0, center[0] - half)), int(min(width, center[0] + half))
    return slice(y0, y1), slice(x0, x1)
```

- `np.ptp(points, axis=0)` is the peak-to-peak (max − min) per axis; `.max()`
  takes the larger extent. The window is a square based on that.
- `half = margin * extent`; the caller chooses the margin. For
  `chest_window`, `margin = 0.5 * CHEST_MARGIN = 0.7`, so `half = 0.7 × extent`
  and the side is `1.4 × extent`.
- The bounds are clamped to the frame. Slices are half-open `[y0, y1)`.
- If the points are outside the frame, the slice can be empty; NumPy handles
  empty slices.

```python
def chest_window(frame, focal, shape, cam_t=None, margin=CHEST_MARGIN):
    """Rows and cols around a chest patch, for the illumination field.
    ...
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
```

- The four corners are `centre ± half·ex ± half·ey`, i.e. the patch square in
  its own tangent plane.
- `cam_t=None` is for callers that already have camera-space centres (none in
  this pipeline; the notebook uses `square_window` directly).
- `project` returns `(4, 2)`; `square_window` then pads.
- The window is a square around the projected patch; for a foreshortened patch
  the square is larger than the patch, which is fine for measuring lighting.

---

## 2.5 `core/paths.py` and `core/compositing.py` (committed helpers)

These are not part of the uncommitted change set, but the new code depends on
them, so a reader following the source needs them.

### 2.5.1 `core/paths.py`

```python
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_LOGO = PROJECT_ROOT / "data" / "assets" / "but_logo.png"


def model_path(name: str | Path) -> str:
    """Bare filenames use models/; other relative paths use the project root.
    ...
    """
    path = Path(name).expanduser()
    if not path.is_absolute():
        path = MODELS_DIR / path if path.parent == Path(".") else PROJECT_ROOT / path
    return str(path.resolve())
```

- `PROJECT_ROOT` is derived from the file location, not from `cwd`, so moving
  the working directory cannot change where checkpoints are found.
- `model_path("yolo26n-pose.pt")` -> `models/yolo26n-pose.pt`.
  `model_path("data/assets/x.png")` -> `<root>/data/assets/x.png`.
- `DEFAULT_LOGO` is the hard-coded logo path used by both `pkh` and `sam3d`.
- `.resolve()` makes the path absolute and normalises `..`.
- `str | Path` is Python 3.10+ syntax; the project runs 3.14, so no
  `from __future__ import annotations` is needed (and the project forbids it).

### 2.5.2 `core/compositing.py`

Quoted and analysed in Part 1 §5.3. Its contract:

- `reference` — the **original** frame, not an accumulating canvas. This is why
  `render` computes `light` before painting anyone.
- `mask` — the region whose mean brightness becomes 1.0. For a chest, the union
  of chest windows.
- Returns `(H, W)` float32 in `[lo, hi]`.
- Only NumPy + OpenCV; no model, no GPU.

The docstring's statement that it is shared "by the logo and jersey notebooks
and by the PKH video script" is accurate; `sam3d` is a third caller.

---

## 2.6 `sam3d/__init__.py`

Empty. Its only purpose is to make `sam3d` a regular package so
`from sam3d.chest import ...` works when the project root is on `sys.path`.
No imports, no side effects.

---

## 2.7 One frame, call by call

This is the exact order for a frame with two gated players, one front and one
back:

```text
overlay_video.main
├── detect(yolo, frame)                        # detect.py
│   ├── YOLO.predict(frame, conf=0.25)         # 640 px, N people
│   └── passes_gate × N                        # torso conf, shoulders, in-frame
│       -> [box_front, box_back]
├── reconstruct(estimator, faces, frame, boxes) # overlay_video.py
│   ├── cvtColor BGR->RGB
│   ├── process_one_image(rgb, bboxes=box_front[None], "body")[0]
│   │   └── body_mesh(output, faces)           # mesh.py
│   │       ├── normals(vertices, faces)       # chest.py
│   │       └── chest_frame(keypoints_3d)      # chest.py
│   ├── drop if |facing| < 0.3
│   ├── same for box_back
│   └── -> [person_front, person_back]
├── render(frame, people, faces, logo)
│   ├── chest_tables(people, faces)            # mesh.py
│   │   ├── build(True)  -> chest_uv_table(front sample)
│   │   └── build(False) -> chest_uv_table(back sample)
│   ├── chest_window × 2 -> chest_mask
│   ├── chest_light(frame, chest_mask)         # chest.py
│   │   └── illumination_field × 2             # core/compositing.py
│   ├── paint_logo(person_front, table_front)
│   │   ├── project(vertices[vertex_ids])
│   │   ├── rasterize(all faces, 2x, ROI, attributes=UV)
│   │   ├── remap(logo, uv_map)
│   │   └── composite
│   └── paint_logo(person_back, table_back)
└── writer.write(result)
```

The important alignment: `chest_tables` returns one table per person **in the
same order** as `people`, and `zip(people, tables)` relies on it.

## 2.8 Notebook vs video: the few deliberate differences

The notebook `notebooks/sam3d_chest_demo.ipynb` uses the same modules, but it is
a single-image demo, so four details differ. They are worth knowing when you
compare the notebook output to a video render.

| Aspect | Notebook (`0836.png`) | Video (`overlay_video.py`) |
|---|---|---|
| Frame acceptance | whole box inside the frame, with a 1 % margin | only the four torso keypoints must be inside |
| Batching | all gated boxes in **one** `process_one_image` call | one call per box (VRAM safety) |
| Profile handling | filters `logo_people` after building all meshes | drops a person inside `reconstruct`, before the table |
| Illumination mask | one square window around the reference torso | union of every person's `chest_window` |

Everything else is shared: the same `gate`, the same `body_mesh`, the same
`chest_tables`, the same `paint_logo`. When the notebook and a video frame
disagree about which player got a logo, check the first and third rows first.

---

# Part 3 — Quick Reference and Self-Check

## 3.1 One-page shape and type sheet

### Frame and detections

| Object | Shape | dtype | Notes |
|---|---|---|---|
| `frame` | `(H, W, 3)` | uint8 | BGR, OpenCV order |
| `rgb` | `(H, W, 3)` | uint8 | RGB, estimator input |
| YOLO boxes | `(N, 4)` | float32 | `[x1,y1,x2,y2]` px |
| YOLO keypoints | `(N, 17, 2)` | float32 | COCO-17, px |
| YOLO keypoint conf | `(N, 17)` | float32 | `[0,1]` |
| gated boxes | `(M, 4)` | float32 | after gate, M ≤ N |

### Mesh

| Object | Shape | dtype | Notes |
|---|---|---|---|
| `pred_vertices` | `(18439, 3)` | float32 -> float64 | body-local, m |
| `pred_cam_t` | `(3,)` | float32 | `(tx, ty, tz)`, m |
| `vertices_cam` | `(18439, 3)` | float64 | camera, m |
| `faces` | `(36874, 3)` | int64 | shared topology |
| `vertex_normals` | `(18439, 3)` | float64 | unit |
| `face_normals` | `(36874, 3)` | float64 | unit |
| `pred_keypoints_3d` | `(70, 3)` | float32 | MHR-70, body-local, m |
| `focal_length` | scalar | float | px, `sqrt(W²+H²)` here |

### Chest frame and table

| Object | Shape | dtype | Notes |
|---|---|---|---|
| `centre` | `(3,)` | float32 | m, body-local |
| `ex`, `ey`, `normal` | `(3,)` | float32 | unit |
| `facing` | scalar | float | `[-1, 1]`, + front |
| `shoulder_width` | scalar | float | m |
| `size` | scalar | float | m, `0.55 × shoulder_width` |
| `triangles` | `(T, 3)` | int32 | vertex indices, e.g. `(344,3)` |
| `vertex_ids` | `(V,)` | int32 | sorted, e.g. `(199,)` |
| `vertex_uv` | `(V, 2)` | float32 | `[0,1]` |
| `face_ids` | `(T,)` | int32 | global face indices |

### Raster and composite

| Object | Shape | dtype | Notes |
|---|---|---|---|
| `attributes` | `(18439, 2)` | float32 | zeros except chest UVs |
| `depth` | `(2h, 2w)` | float32 | metres, `+inf` uncovered |
| `face_id` | `(2h, 2w)` | int32 | `-1` uncovered |
| `uv_map` | `(2h, 2w, 2)` | float32 | `[0,1]` |
| `rgba` | `(2h, 2w, 4)` | float32 | `[0,1]` |
| `alpha` | `(2h, 2w)` -> `(h, w)` | float32 | `[0, 0.93]` |
| `premultiplied` | `(h, w, 3)` -> `(h, w, 3)` | float32 | `[0,1]` |
| `light` | `(H, W)` | float32 | `[0.43, 1.93]` product |

## 3.2 Constants cheat sheet

| Constant | Value | Unit | Effect |
|---|---|---|---|
| `CHEST_CENTRE` | 0.32 | fraction | centre between shoulders (0) and hips (1) |
| `CHEST_SIZE` | 0.55 | fraction of shoulder width | patch side |
| `CHEST_FACING` | 0.2 | dot product | front-face threshold |
| `SKIN_OFFSET` | 0.008 | m | vertex lift along normals |
| `INK_OPACITY` | 0.93 | fraction | logo opacity |
| `WRINKLE` | 3.0 | texture px per brightness slope | fold displacement |
| `CHEST_MARGIN` | 1.4 | multiple of patch side | illumination window |
| `arm_radius` | 0.06 | m | arm exclusion radius |
| `MIN_TORSO_CONF` | 0.5 | confidence | gate |
| `MIN_SHOULDER` | 0.04 | fraction of frame width | gate |
| `MIN_FACING_2D` | 0.3 | cosine | profile drop |
| `YOLO_CONF` | 0.25 | confidence | detector |
| `supersample` | 2 | factor | antialiasing |
| `aa_sigma` | 1.6 | px | alpha feather |
| `margin` (paint ROI) | 60 | px | room for blur/border |

## 3.3 Conventions checklist

- **BGR vs RGB:** OpenCV frames and the logo are BGR/BGRA. The estimator gets
  RGB. Convert once per frame.
- **+x / +y / +z in camera space:** right / down / away.
- **`facing`:** `+` front (player's chest toward camera), `-` back. The stored
  `normal` is flipped to point at the camera in both cases.
- **`u` direction:** always image left -> right on screen, because the back
  view multiplies by `-1`.
- **`v` direction:** always image top -> bottom, never flipped.
- **Depth:** metres along `+z`, not normalised. Near clip is 0.05 m.
- **UV origin:** `(0,0)` is the logo's top-left, `(1,1)` its bottom-right.
- **`face_id = -1`:** uncovered pixel; never index an array with it directly.
- **ROI coordinates:** `(x0, y0, x1, y1)` with `x1`/`y1` exclusive, in the
  pixel units of the call (scaled by 2 in `paint_logo`).
- **`np.ptp`:** peak-to-peak; in NumPy 2.x use `np.ptp(a, axis=...)`, not
  `a.ptp()`.
- **Slices:** `square_window` returns `(rows, cols)` as `slice` objects, ready
  for `image[window]`.

## 3.4 Self-check questions

Try to answer before reading the answer. Each answer is deliberately short.
Questions 1–8 are the core set; 9–12 are extra checks on design choices.

**1. Why is `f = sqrt(W² + H²)` and not the real camera focal length?**

Because the estimator is called without intrinsics and without a FOV
estimator. The library's default `cam_int` uses the image diagonal as the focal
length and the image centre as the principal point. The estimator builds its
camera condition from that default and returns the same value as
`focal_length`, so projecting with it is self-consistent and puts the mesh back
on the player, even though it is not the broadcast camera's true focal length.

**2. What are the units of `pred_vertices`, `pred_cam_t`, `size` and
`SKIN_OFFSET`?**

Metres. MHR's skinned vertices are divided by 100 inside the model, so the
output is in metres; `pred_cam_t` is a translation in the same space; the patch
side is `0.55 × shoulder_width` in metres; the lift is 0.008 m.

**3. In a front view, which way does the raw `normal = ex × ey` point, and why
does the code flip it?**

It points **away** from the camera (`+z`), because `ex` points image-right and
`ey` points down. The flip makes it point **at** the camera (`-z`), which is the
outward normal of the visible chest surface. The dot-product filter then keeps
the triangles whose normals agree with the visible surface.

**4. How can the same code paint a back view without a second branch?**

For a back view `ex` points image-left, so `ex × ey` already points at the
camera and no flip is applied. In both views `normal` ends up pointing at the
camera, and the same `face_normal · normal > 0.2` test selects the visible torso
surface. Only `u` is mirrored so the logo reads left-to-right.

**5. Why doesn't the logo paint over a forearm held in front of the chest?**

`rasterize` depth-tests the **whole body**. At a pixel covered by the forearm,
the nearest triangle is an arm triangle. `chest_face[face_id]` is false there,
so `visible` is false and `alpha` is zero. No SAM 2 mask is involved.

**6. What replaces the segmentation mask, and what is the cost of that
replacement?**

The mesh surface itself: only pixels whose nearest face is a selected chest
triangle are painted. The cost is that there is no observed silhouette to clip
against, so if the estimated mesh is too wide or misplaced, the logo can spill
onto the background.

**7. What do `supersample=2`, `INTER_AREA` and `aa_sigma=1.6` each do?**

Supersampling rasterizes at 2× in both axes, so triangle edges are sampled
finely. `INTER_AREA` downsamples by box-averaging, which is a correct
anti-aliasing filter. `aa_sigma` blurs only the alpha at full resolution,
feathering the logo edge without blurring its interior.

**8. Why is the illumination field computed before any logo is painted?**

Because it must describe the **original** frame's lighting. If it were computed
after the first logo, the first logo's bright red would contaminate the
brightness used for the second player. `render` computes one field from the
untouched frame and passes it to every `paint_logo` call.

**9. Why are there at most two chest tables per frame, and who is the
representative?**

All meshes share topology, so a table's UVs are reusable. But the triangle
selection depends on pose and shape, so one table is built per facing from the
largest player of that facing. The largest player is normally the broadcast
subject, so the subject's logo is built from their own mesh and background
players reuse it.

**10. Why does the video drop players with `|facing| < 0.3`?**

Near a profile the sign of `facing` is unstable. A sign flip would switch
between the front and back tables and mirror `u`, making the logo jump between
the chest and the back from frame to frame. Dropping those players avoids the
flicker at the cost of no logo on profile views.

**11. Why is there no `chest_uv_map.npz`?**

The table is cheap to rebuild (a few hundred triangles) and depends on the
frame's pose and on which player is the representative. Persisting it would
save milliseconds and introduce a stale-cache failure mode. The `.gitignore`
entry for `*.npz` is a precaution, not evidence that a file exists.

**12. What happens if the logo asset is 3-channel BGR instead of 4-channel
BGRA?**

`cv2.imread(..., IMREAD_UNCHANGED)` would return `(512, 512, 3)`. In
`paint_logo`, `rgba` would have 3 channels, `rgba[..., 3]` would raise an
`IndexError`, and the pipeline would stop. The bundled `but_logo.png` is BGRA,
which is why this has not been hit.

## 3.5 The twelve things to remember

1. The mesh is a fixed 18 439-vertex / 36 874-triangle MHR body; only positions
   change, never indices.
2. `f = sqrt(W² + H²)`; the principal point is the image centre.
3. `vertices_cam = pred_vertices + pred_cam_t`, both in metres.
4. Body-local and camera axes are parallel; only translation differs.
5. `facing` is the raw normal's `z`; `+` means the player faces the camera.
6. The stored chest normal is flipped to point at the camera in both views.
7. `u` is mirrored for back views; `v` is not.
8. The chest frame comes from MHR-70 keypoints 5, 6, 9, 10, not from COCO-17.
9. Chest triangles pass three filters: UV box overlap, normal agreement, not
   an arm.
10. The z-buffer covers the whole body, so arms occlude the logo without a mask.
11. UVs are interpolated barycentrically per pixel, then sampled with one
    `cv2.remap`.
12. The print is 93 % opaque and shaded by a two-scale brightness field; folds
    are faked by shifting the lookup along its gradient.

## 3.6 Glossary for the companion model

| Term | Meaning in this document |
|---|---|
| MHR | Meta Human Rig, the parametric body model used by SAM 3D Body |
| topology | the fixed vertex/face indexing shared by every reconstructed body |
| UV | a 2D coordinate on a surface; here the chest patch coordinate in `[0,1]²` |
| UV map | an image where each pixel stores its `(u, v)` |
| z-buffer / depth buffer | an image storing the nearest depth seen so far per pixel |
| rasterize | convert projected triangles into covered pixels with interpolated values |
| barycentric | coordinates that express a point as a weighted sum of triangle corners |
| premultiplied alpha | RGB already multiplied by alpha, so transparent pixels are zero |
| mIoU | mean intersection-over-union, a segmentation metric (not used in `sam3d`) |
| MHR-70 | the 70-keypoint skeleton returned by SAM 3D Body |
| COCO-17 | the 17-keypoint skeleton returned by YOLO-Pose |
| ROI | region of interest, a rectangular sub-image |
| `cam_t` | the 3-vector that translates body-local vertices into camera space |
| `facing` | signed view indicator derived from the chest normal |

## 3.7 Known limits and failure map

These are properties of the method, documented in `README.md`; they are not
bugs to fix before the study.

| Symptom | Cause | Where |
|---|---|---|
| Logo on spectators / staff | the gate is pose-based and has no "is the subject" test; every gated person gets a mesh | `detect.gate` |
| Background player's logo slightly off-centre | reuses the representative's UV table for that facing | `mesh.chest_tables` |
| Overlapping players: the later one's logo wins | people are composited sequentially; there is no depth test between people | `overlay_video.render` |
| Logo spills past the jersey edge | no silhouette mask; the mesh is the support region | `paint_logo` |
| Logo drifts or resizes on a turning torso | per-frame keypoints and mesh noise; no tracking | `chest_frame`, `reconstruct` |
| Logo jumps front/back near profile | sign instability of `facing`; avoided by the 0.3 drop | `reconstruct` |
| Print looks sheared on a twist | a single tangent-plane patch over a curved, twisted torso | `chest_frame` |
| Print about 1.9× `pkh`'s area | `CHEST_SIZE` 0.55 vs `pkh`'s `LOGO_WIDTH_FRACTION` 0.45 (different definitions; observed area ratio) | `chest.py` |
| Different people painted than `pkh` | YOLO runs at 640 here and 320 in `pkh`; `pkh` additionally drops masks under 3000 px² | `detect.detect` |
| Part of the logo disappears | an arm/hand is genuinely in front, or the mesh is wrong | z-buffer |
| Logo edge is hard | supersampling/alpha disabled, or a very small patch | `paint_logo` |
| Back-view logo mirrored wrongly | `u` mirror is intentional; `v` is not mirrored | `chest_uv_table` |
| Output has no audio | `VideoWriter` writes video only | `overlay_video.main` |

---

## Appendix A — Why this design is the right one for the study

The proposal compares three geometric approaches on the same clips. The
`sam3d` method's contribution is precisely the thing a planar homography cannot
do:

- The mesh has **per-vertex depth**, so foreshortening and self-occlusion are
  handled by geometry rather than by a mask.
- The chest frame is **anatomical**, so the logo follows the torso's rotation,
  not the image axes.
- The z-buffer handles **arms in front of the chest**, which a flat quad cannot.
- The UV table is **reusable across people** because of fixed topology, which
  keeps the per-frame cost low.

Its weaknesses are equally clear and should be reported as findings:

- The support region is the **estimated mesh**, not the observed fabric, so mesh
  errors become logo errors with no mask to contain them.
- The chest frame is a **tangent-plane approximation**; a strongly curved or
  twisted torso shears the print.
- The method is **per-frame**, so it inherits the estimator's jitter.
- The fold response is an **image-space heuristic**, not a physical model.

That is the honest whitebox picture: a real 3D surface, a real depth test, and
two deliberate approximations (tangent-plane UVs, image-space folds) that make
it practical.

---

*End of guide. This file is temporary and untracked; it is not part of the
deliverable.*
