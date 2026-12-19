"""reconstruction/s2_ball/pipeline.height_map with one change for speed: the edge-aware smoothing of the focus
heights is solved on a coarser grid (ds 8 instead of 4: a quarter of the unknowns). The ball model only takes the
substrate level from those heights, so the coarser grid costs no accuracy and saves about 3 s on the team server."""
import numpy as np
from scipy.ndimage import gaussian_filter, shift as nshift

from reconstruction.s2_ball import ball_model as G
from reconstruction.s2_ball import focus as FO
from reconstruction.s2_ball.pipeline import CFG


def focus(F, H, ds):
    c = FO.CFG
    E = FO.energy(F, c["sigma"], c["window"])
    h, k = FO.peak(E, H)
    conf = E.max(0) / (np.percentile(E, 10, axis=0) + 1e-6)
    guide = gaussian_filter(np.take_along_axis(F, k[None], 0)[0].astype(np.float32), 1.5)
    hs = FO.smooth_edge(h, conf, guide, lam=c["lam"], sig_i=c["sig_i"], cpow=c["cpow"], ds=ds)
    return hs, conf, guide


def height_map(frames, heights, absd4, pixel_nm, image_stig0=None, ds=8):
    c = CFG["ball"]
    px = pixel_nm * 1e-3
    F, H = np.asarray(frames), np.asarray(heights, float)
    hs, cf, gd = focus(F, H, ds)
    hb, info = G.estimate(hs, cf, np.asarray(absd4).astype(np.float32), px, c["est"], guide=gd)
    out = dict(balls=len(info["discs"]), ncut=info["ncut"], shift=(0.0, 0.0))
    if image_stig0 is not None:
        import cv2
        I0 = np.asarray(image_stig0)
        s0 = G.register_shift(cv2.resize(gd, (I0.shape[1], I0.shape[0]), interpolation=cv2.INTER_AREA), I0, 2.0)
        fac = F.shape[2] / I0.shape[1]
        sh = (fac * s0[0], fac * s0[1]) if s0[2] > 0.05 else (0.0, 0.0)
        hb = nshift(hb, sh, order=1, mode="nearest")
        out["shift"] = sh
    return hb, out
