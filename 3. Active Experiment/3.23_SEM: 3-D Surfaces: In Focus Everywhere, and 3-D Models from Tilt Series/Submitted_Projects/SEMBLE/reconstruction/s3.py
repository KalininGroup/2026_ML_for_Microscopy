"""S3: tilt series to a 3-D model (PLY, um), the top-view floor.

Same idea as the bench solver solvers/s3_topview_baseline, on recorded frames instead of a live twin:
  1. Take the view nearest to 0 deg tilt (the top view) and its focus stack.
  2. Height per pixel from focus: reconstruction.s2.reconstruct (Petar's depth from focus, his tuned parameters).
     His focus window (21 px) was tuned on 2048 px wide frames; it is scaled with the frame width, so 11 px at
     1024 (S3 seed 3, harness truth: S3-d F 0.181 -> 0.188, S3-a 0.260 -> 0.278).
  3. The height map becomes a triangle mesh: every MESH_STEP-th pixel a vertex, x, y in the stage frame relative to
     the centre of the field (image axes turned by meta["angle_deg"]), z up, all in um.
It cannot see the sides of particles or anything under an overhang, so recall stays limited. The other views are
not used yet; they are where stereo (Petar's aBSD method) would add the sides.

meta.json (INTERFACES.md, kind tilt_series), per frame: file, wd_mm, tilt_deg, rot_deg. Optional, used if there:
  meta["pixel_um"] (else pixel_nm / 1000), meta["angle_deg"] (image axes to stage axes, default 0),
  frame["height_um"] (the focus height of that frame above the stub: then z is height above the stub).
"""
from __future__ import annotations

import numpy as np

from reconstruction import s2

MESH_STEP = 2       # every n-th pixel of the height map becomes a vertex


def top_view(meta: dict) -> list:
    """Indices of the frames of the view with the smallest tilt (ties: rotation 0 first)."""
    views = {}
    for i, f in enumerate(meta["frames"]):
        key = (round(float(f.get("tilt_deg", 0.0)), 3), round(float(f.get("rot_deg", 0.0)), 3) % 360)
        views.setdefault(key, []).append(i)
    best = min(views, key=lambda k: (abs(k[0]), k[1]))
    return views[best]


def height_map(frames: list, meta: dict, params: dict | None = None) -> np.ndarray:
    """Height (um) per pixel of the top view. Above the stub when the frames carry height_um."""
    idx = top_view(meta)
    sub = [meta["frames"][i] for i in idx]
    if len(sub) < 3:
        raise ValueError("the top view has %d frames; depth from focus needs at least 3" % len(sub))
    params = dict(params or {})
    if "window_px" not in params:
        w = int(np.asarray(frames[idx[0]]).shape[1])
        params["window_px"] = max(5, int(round(s2.PARAMS["window_px"] * w / 2048)) | 1)    # odd, >= 5
    res = s2.reconstruct([frames[i] for i in idx], {**meta, "frames": sub}, params)
    h = res["height_um"].astype(np.float64)
    # s2 gives height above the focus plane of the largest WD; move it to height above the stub if we know it
    low = max(sub, key=lambda f: f["wd_mm"])
    if "height_um" in low:
        h += float(low["height_um"])
    return h


def mesh(height_um: np.ndarray, pixel_um: float, angle_deg: float = 0.0, step: int = MESH_STEP):
    """Vertices (n, 3) and triangles (m, 3) of a height map. Rows run towards -y, as in the images."""
    h = np.asarray(height_um, float)[::step, ::step]
    p = pixel_um * step
    H, W = h.shape
    xx = (np.arange(W) - W / 2 + 0.5) * p
    yy = (H / 2 - np.arange(H) - 0.5) * p
    X, Y = np.meshgrid(xx, yy)
    if angle_deg:
        c, s = np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))
        X, Y = c * X - s * Y, s * X + c * Y
    V = np.column_stack([X.ravel(), Y.ravel(), h.ravel()])
    idx = np.arange(H * W).reshape(H, W)
    a, b, c_, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    F = np.concatenate([np.column_stack([a, c_, b]), np.column_stack([b, c_, d])])
    return V, F


def write_ply(path: str, V: np.ndarray, F: np.ndarray) -> None:
    """Binary little endian PLY, the format server/app/ply.py reads."""
    V = np.ascontiguousarray(V, dtype="<f4")
    fd = np.empty(len(F), dtype=[("n", "u1"), ("i", "<u4", (3,))])
    fd["n"], fd["i"] = 3, F
    header = ["ply", "format binary_little_endian 1.0", "comment units: um", f"element vertex {len(V)}",
              "property float x", "property float y", "property float z", f"element face {len(F)}",
              "property list uchar uint vertex_indices", "end_header\n"]
    with open(path, "wb") as f:
        f.write("\n".join(header).encode("ascii"))
        f.write(V.tobytes())
        f.write(fd.tobytes())


def reconstruct(frames: list, meta: dict, out_path: str) -> None:
    """INTERFACES.md: write a PLY mesh in um, x, y along the stage axes at zero tilt and rotation, relative to the
    centre of the field, z up."""
    pixel_um = float(meta["pixel_um"]) if "pixel_um" in meta else float(meta["pixel_nm"]) / 1000.0
    V, F = mesh(height_map(frames, meta), pixel_um, float(meta.get("angle_deg", 0.0)))
    write_ply(out_path, V, F)
