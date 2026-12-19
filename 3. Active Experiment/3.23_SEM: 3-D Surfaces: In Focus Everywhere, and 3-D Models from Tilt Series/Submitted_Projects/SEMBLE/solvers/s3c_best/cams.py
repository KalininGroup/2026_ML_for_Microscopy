"""Scaled-orthographic cameras from the stage metadata (the geometry of mlm3.sem.api.view_to_region, inverted).

Region frame: x, y from the region centre along the stage axes at zero tilt and rotation, z above the stub surface
(um). A frame sees the point X through
    chamber (A, B) from the pivot, depth h towards the gun,
    pixel (col, row) = (W/2 - 0.5 + U / px, H/2 - 0.5 - V / px),   (U, V) = R(-angle) (A - sx, B - sy).
So  [col, row, h] = K X + k  is affine in X (3 x 3 matrix K per frame): P = K[:2], depth = K[2].
"""
import json, math
from pathlib import Path
import numpy as np

STAGE_R_SIGN = -1.0   # SEMCAL["stage_r_sign"], the calibrated sense of the stage rotation


class Cam:
    def __init__(self, fr, meta, shape):
        H, W = shape
        self.name, self.tilt, self.rot = fr["name"], fr["tilt_deg"], fr["rot_deg"]
        self.shape = shape
        px = fr["pixel_um"]
        ang = math.radians(fr["image_angle_deg"])
        t = math.radians(fr["tilt_deg"])
        r = math.radians(STAGE_R_SIGN * fr["rot_deg"])
        roi = np.array(meta["roi_um"], float)
        piv = np.array(meta["pivot_mm"], float)
        sx = (fr["stage_x_mm"] - piv[0]) * 1e3
        sy = (fr["stage_y_mm"] - piv[1]) * 1e3
        # X (region) -> pivot frame p = X + (roi, 0)
        # rotation about z: A = x2 cos r - y2 sin r ; y1 = x2 sin r + y2 cos r
        Rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
        # tilt about x: B = y1 cos t - z sin t ; h = y1 sin t + z cos t
        Rx = np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])
        M = Rx @ Rz                                    # p -> (A, B, h)
        off = M @ np.array([roi[0], roi[1], 0.0])
        # (U, V) = R(-ang) (A - sx, B - sy)
        Rm = np.array([[math.cos(ang), math.sin(ang)], [-math.sin(ang), math.cos(ang)]])
        UV = np.zeros((3, 3)); UV[:2, :2] = Rm
        UV[2, 2] = 1.0
        MM = UV @ M                                    # X -> (U, V, h) up to offsets
        c0 = UV @ (off - np.array([sx, sy, 0.0]))
        # col = W/2 - .5 + U/px ; row = H/2 - .5 - V/px
        K = np.array([MM[0] / px, -MM[1] / px, MM[2]])
        k = np.array([W / 2 - 0.5 + c0[0] / px, H / 2 - 0.5 - c0[1] / px, c0[2]])
        self.K, self.k, self.px = K, k, px
        self.center_h = float(k[2])
        self.dir = np.linalg.inv(K) @ np.array([0, 0, 1.0])   # ray direction (towards the gun) in the region frame

    def project(self, X):
        """X (..., 3) um region frame -> col, row, depth (h towards the gun, um)."""
        X = np.asarray(X, float)
        out = X @ self.K.T + self.k
        return out[..., 0], out[..., 1], out[..., 2]

    def backproject(self, col, row, h):
        """pixel + depth -> region point (..., 3)."""
        v = np.stack([np.asarray(col, float), np.asarray(row, float), np.asarray(h, float)], -1) - self.k
        return v @ np.linalg.inv(self.K).T

    def affine_at_z(self, z):
        """Map from region (x, y) at height z to pixel (col, row): 2x3 affine."""
        A = self.K[:2, :2]
        b = self.k[:2] + self.K[:2, 2] * z
        return np.hstack([A, b[:, None]])


def load_series(folder):
    folder = Path(folder)
    meta = json.load(open(folder / "meta.json"))
    cams, imgs = [], []
    for fr in meta["frames"]:
        im = np.load(folder / (fr["name"] + ".npy"))
        imgs.append(im)
        cams.append(Cam(fr, meta, im.shape))
    return meta, cams, imgs
