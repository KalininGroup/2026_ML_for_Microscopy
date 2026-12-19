"""S2-b / S2-a ball pipeline: stigmator estimate from a few images, then the height map from an InLens focus stack plus one aBSD set.
No truth anywhere. Settings in frozen_j.json (stig step 6, sigma 2 px, clamp 6; ball model options).
Stigmator and ball-model code copied from console_work/i_code/i_final.py (Task I) of Petar's Console session."""
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, shift as nshift
from . import ball_model as G
from .focus import focus

CFG = json.load(open(Path(__file__).with_name("frozen_j.json")))


def sharpness(im, sg):
    f = im.astype(np.float32)
    return float((gaussian_filter(f, sg, order=(0, 1)) ** 2 + gaussian_filter(f, sg, order=(1, 0)) ** 2).mean())


def stig_estimate(stigs, images, c=None):
    """Best stigmator (x, y) from images of one field at the settings (0,0), (+-step,0), (0,+-step): peak of a paraboloid
    fitted to the log of the gradient energy, clamped to +-limit. Returns (estimate, number of images used)."""
    c = CFG["stig"] if c is None else c
    S = np.asarray(stigs, float); I = np.asarray(images); st = c["step"]
    m = ((np.abs(S) == st) | (S == 0)).all(1) & (S == 0).any(1); S, I = S[m], I[m]
    y = np.log([sharpness(im, c["sigma_px"]) for im in I])
    A = np.column_stack([np.ones(len(S)), S[:, 0], S[:, 1], S[:, 0] ** 2, S[:, 1] ** 2]); co = np.linalg.lstsq(A, y, rcond=None)[0]
    q = np.array([-co[1] / (2 * co[3]) if co[3] < 0 else np.sign(co[1]) * c["limit"],
                  -co[2] / (2 * co[4]) if co[4] < 0 else np.sign(co[2]) * c["limit"]])
    return np.clip(q, -c["limit"], c["limit"]), int(m.sum())


def height_map(frames, heights, absd4, pixel_nm, image_stig0=None, cfg=None):
    """Height map in um (same convention and offset as `heights`, relative to the start working distance).
    frames: (N, H, W) uint8 InLens stack; heights: (N,) um; absd4: (4, H, W) aBSD segments A, B, C, D at one height;
    image_stig0: optional image of the same field at stigmator (0, 0); the stigmator shifts the image, and the scored truth is
    in the stig (0, 0) frame, so the map is shifted into it. Returns (height_um, info)."""
    c = (CFG if cfg is None else cfg)["ball"]; px = pixel_nm * 1e-3
    st = dict(F=np.asarray(frames), H=np.asarray(heights, float))
    h, hs, cf, gd = focus(st)
    hb, info = G.estimate(hs, cf, np.asarray(absd4).astype(np.float32), px, c["est"], guide=gd)
    out = dict(balls=len(info["discs"]), ncut=info["ncut"], shift=(0.0, 0.0))
    if image_stig0 is not None:
        import cv2
        I0 = np.asarray(image_stig0); s0 = G.register_shift(cv2.resize(gd, (I0.shape[1], I0.shape[0]), interpolation=cv2.INTER_AREA), I0, 2.0)
        fac = st["F"].shape[2] / I0.shape[1]; sh = (fac * s0[0], fac * s0[1]) if s0[2] > 0.05 else (0.0, 0.0)
        hb = nshift(hb, sh, order=1, mode="nearest"); out["shift"] = sh
    return hb, out
