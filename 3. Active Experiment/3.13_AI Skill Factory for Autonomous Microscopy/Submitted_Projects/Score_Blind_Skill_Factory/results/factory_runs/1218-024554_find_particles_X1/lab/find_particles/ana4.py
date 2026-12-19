import importlib.util
import pickle
import sys
import numpy as np
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
SK = "<repo>/results/factory_runs/1218-024554_find_particles_X1/loop5/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skill_try0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

out = []
for seed in [int(s) for s in sys.argv[1:]]:
    r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    ox, oy = r["truth"]["offset_nm"]
    x0, y0 = r["x0y0"]
    M = np.array(r["out"]["image_to_stage"]); pxn = r["out"]["pixel_nm"]; px = pxn * 1e-9
    tile0 = [t for t in r["tiles"] if t[0] == (0, 0)][0][1].astype(float)
    n = tile0.shape[0]
    Minv = np.linalg.inv(M)
    s = ndi.gaussian_filter(tile0, 1.0)
    rr_ = s - ndi.gaussian_filter(s, 12)
    sig = 1.4826 * np.median(np.abs(rr_ - np.median(rr_)))
    dev = ndi.gaussian_filter(np.abs(rr_), 1.0)
    edge = dev > 3 * sig
    fine = ndi.binary_opening(ndi.binary_fill_holes(ndi.binary_closing(edge, iterations=4)), iterations=1)
    fl, nf = ndi.label(fine)
    for p in r["particles"]:
        if p["material"] != "MgO":
            continue
        v = np.array([p["x_nm"] - ox - x0 * 1e9, p["y_nm"] - oy - y0 * 1e9])
        pr, pc = (v @ Minv) / pxn + (n - 1) / 2.0
        if not (40 < pr < n - 40 and 40 < pc < n - 40):
            continue
        D = float(p["equivalent_diameter_nm"])
        if D < 30 or D > 100:
            continue
        ir, ic = int(round(pr)), int(round(pc))
        lab = fl[ir - 3:ir + 4, ic - 3:ic + 4]
        ids = np.unique(lab[lab > 0])
        if len(ids) != 1:
            continue
        mask = fl == ids[0]
        area = mask.sum()
        dA = np.sqrt(4 * area / np.pi) * pxn
        rr, cc = np.nonzero(mask)
        # ring moment: weights = edge energy above noise inside dilated mask
        md = ndi.binary_dilation(mask, iterations=3)
        w = np.clip(dev - 1.5 * sig, 0, None) * md
        w2 = np.clip(dev - 3.0 * sig, 0, None) * md
        R, C = np.mgrid[0:n, 0:n]
        W = w.sum(); r0 = (w * R).sum() / W; c0 = (w * C).sum() / W
        rms = np.sqrt((w * ((R - r0) ** 2 + (C - c0) ** 2)).sum() / W) * pxn
        W2 = w2.sum(); r2 = (w2 * R).sum() / W2; c2 = (w2 * C).sum() / W2
        rms2 = np.sqrt((w2 * ((R - r2) ** 2 + (C - c2) ** 2)).sum() / W2) * pxn
        # mask rms radius (filled): s/sqrt(6)*... for uniform square rms r = s/sqrt(6)
        mr0, mc0 = rr.mean(), cc.mean()
        mrms = np.sqrt(((rr - mr0) ** 2 + (cc - mc0) ** 2).mean()) * pxn
        out.append((D, p["size_nm"]["a"], dA, rms * np.sqrt(3), rms2 * np.sqrt(3), mrms * np.sqrt(6), area))
out = np.array(out)
print("n", len(out))
names = ["dA (area)", "ring moment w1.5*sqrt3", "ring moment w3*sqrt3", "mask rms*sqrt6"]
for k, nm in enumerate(names):
    y = out[:, 2 + k]
    A = np.vstack([out[:, 0], np.ones(len(out))]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    print("%-26s corr %.3f slope %.2f icpt %.1f resid std %.1f nm (equiv. D err %.1f nm)  median(y-D) %.1f" % (nm, np.corrcoef(out[:, 0], y)[0, 1], coef[0], coef[1], res.std(), res.std() / abs(coef[0]), np.median(y - out[:, 0])))
    # robust
    keep = np.ones(len(out), bool)
    for _ in range(5):
        coef, *_ = np.linalg.lstsq(A[keep], y[keep], rcond=None)
        res = y - A @ coef
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        keep = np.abs(res) < 3 * mad
    from scipy.stats import spearmanr
    print("      robust fit slope %.2f icpt %.1f resid sigma %.1f nm -> D err %.1f nm; inliers %d/%d; spearman %.2f" % (coef[0], coef[1], mad, mad / abs(coef[0]), keep.sum(), len(out), spearmanr(out[:, 0], y)[0]))
