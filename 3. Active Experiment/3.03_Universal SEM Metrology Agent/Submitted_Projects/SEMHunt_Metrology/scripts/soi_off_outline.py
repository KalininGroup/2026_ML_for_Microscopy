"""Offline: particle_center variants on saved final frames. Args: run_dir:frame:tx:tz ..."""
import sys, json, math
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, "src")
from semhunt.scope import Frame
from semhunt import physics as ph
from semhunt.solvers import gap_particle as gp

def center_v2(f, u0, v0, r_max_um=1.5, frac=0.3):
    H, W = f.img.shape
    hw = int(math.ceil(r_max_um / f.pix))
    a0, a1 = max(0, int(v0) - hw), min(H, int(v0) + hw + 1)
    b0, b1 = max(0, int(u0) - hw), min(W, int(u0) + hw + 1)
    win = f.img[a0:a1, b0:b1].astype(np.float32)
    rn = win - np.median(win, axis=1)[:, None]
    rs = ndi.gaussian_filter(rn, max(0.7, 0.02 / f.pix))
    yy, xx = np.mgrid[a0:a1, b0:b1]
    r2 = (xx - u0) ** 2 + (yy - v0) ** 2
    near = r2 <= (0.15 / f.pix) ** 2
    top = float(rs[near].max())
    m = ndi.binary_fill_holes(rs > frac * top)
    m = ndi.binary_opening(m, structure=np.ones((3, 3), bool))
    lab, nl = ndi.label(m)
    dist = np.where(m, r2, np.inf); k = int(np.argmin(dist))
    if not np.isfinite(dist.ravel()[k]) or dist.ravel()[k] > (0.15 / f.pix) ** 2:
        return None
    sel = lab == lab.ravel()[k]
    if sel[0].any() or sel[-1].any() or sel[:, 0].any() or sel[:, -1].any():
        return "border"
    uc, vc = float(xx[sel].mean()), float(yy[sel].mean())
    x, z = f.xz(uc, vc)
    return {"x": float(x), "z": float(z), "d": 2 * math.sqrt(sel.sum() / math.pi) * f.pix}

for arg in sys.argv[1:]:
    run, fr, tx, tz = arg.split(":"); tx, tz = float(tx), float(tz)
    a = np.array(Image.open(f"{run}/frames/{fr}.png")).astype(np.float32)
    c = json.load(open(f"{run}/frames/{fr}.json"))["controls"]
    pix = ph.DISPLAY_W_M / c["mag"] / a.shape[1] * 1e6 * ph.field_scale(c["wd"], c["focus"])
    f = Frame(a, c["stageX"] * 1e6, c["stageY"] * 1e6, pix, c["mag"])
    p = gp.locate_in_final(f, *f.center)
    q = gp.particle_center(f, p["u"], p["v"])
    out = [f"{run.split('/')[-1][16:35]} {fr} pix {pix:.4f}", "cur " + (f"({q['x']-tx:+.3f},{q['z']-tz:+.3f}) d {q['d']:.2f}" if q else "None")]
    for fr_ in (0.3, 0.4):
        r = center_v2(f, p["u"], p["v"], frac=fr_)
        out.append(f"v2@{fr_} " + (f"({r['x']-tx:+.3f},{r['z']-tz:+.3f}) d {r['d']:.2f}" if isinstance(r, dict) else str(r)))
    print(" | ".join(out))
