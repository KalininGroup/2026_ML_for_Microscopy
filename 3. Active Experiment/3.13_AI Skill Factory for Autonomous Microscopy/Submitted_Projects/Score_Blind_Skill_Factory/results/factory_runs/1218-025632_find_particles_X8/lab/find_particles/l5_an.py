"""Offline analysis of l5_<seed>.pkl: for each true wanted particle, the contrast in the survey frame and whether a blob
was found / returned. Uses truth (development only)."""
import pickle, sys, math
import numpy as np
from scipy import ndimage as ndi

BASE = "<repo>/results/factory_runs/1218-025632_find_particles_X8/"
LAB = BASE + "lab/find_particles/"
seed = int(sys.argv[1])
D = pickle.load(open(LAB + "l5_%d.pkl" % seed, "rb"))
a, px, inf, res, truth, wanted, allp = D["a"], D["px"], D["inf"], D["res"], D["truth"], D["wanted"], D["allp"]
P = np.array(res["axes_matrix_P"]); Xc = np.array(res.get("mag_offset_nm", [0, 0]))
n = a.shape[0]
ox, oy = truth["offset_nm"]; cx0, cy0 = truth["centre_nm"]
p0 = np.array([float(res["positions_nm"][0][0]), float(res["positions_nm"][0][1])])
# skill frame of a blob: position = p0start + X ; truth frame = skill frame + offset
# the stage start position in skill frame:
start = np.array([cx0, cy0])          # centre_nm = stage readback at start (skill frame)
feat = np.array(inf["_feat"]) if "_feat" in inf else np.zeros((0, 7))
print("blobs in window", len(feat), "final", len(res["positions_nm"]))


def blob_xy(cr, cc):
    q0 = np.array([cr - (n - 1) / 2.0, cc - (n - 1) / 2.0])
    X = -px * (P.T @ q0) - Xc
    return start + X


bxy = np.array([blob_xy(f[0], f[1]) for f in feat]) if len(feat) else np.zeros((0, 2))
rxy = np.array(res["positions_nm"])
wxy = np.array([[p["x_nm"] - ox, p["y_nm"] - oy] for p in wanted])
wd = np.array([p["equivalent_diameter_nm"] for p in wanted])
# contrast map for the frame (same as detector): background-normalised smoothed -contrast / MAD
sg = float(np.clip(0.2 * 40 / px, 1.0, 3.0))
g = ndi.gaussian_filter(a / np.maximum(ndi.gaussian_filter(a, 25), 1e-9) - 1.0, sg)
mad = 1.4826 * np.median(np.abs(g - np.median(g)))
dark = -g / mad


def pix(xy):
    q = -(P @ ((xy - start + Xc) / px))     # inverse of X = -px P^T q - Xc  -> q = -P (X+Xc)/px
    return q + (n - 1) / 2.0


stat = []
for i, w in enumerate(wxy):
    r, c = pix(w)
    ri, ci = int(round(r)), int(round(c))
    rad = max(2, int(0.35 * wd[i] / px))
    if not (rad < ri < n - rad and rad < ci < n - rad):
        stat.append((np.nan, 0, 0, 0)); continue
    patch = dark[ri - rad:ri + rad + 1, ci - rad:ci + rad + 1]
    pk = float(patch.max())
    db = np.min(np.hypot(bxy[:, 0] - w[0], bxy[:, 1] - w[1])) if len(bxy) else 1e9
    dr = np.min(np.hypot(rxy[:, 0] - w[0], rxy[:, 1] - w[1])) if len(rxy) else 1e9
    tol = 0.5 * wd[i] + 5
    stat.append((pk, db <= tol, dr <= tol, wd[i]))
stat = np.array(stat, float)
ok = ~np.isnan(stat[:, 0])
print("true wanted in frame", ok.sum(), "of", len(wanted))
pk = stat[ok, 0]; hasb = stat[ok, 1] > 0; ret = stat[ok, 2] > 0
print("peak darkness (sigma) at true positions: pct 10/25/50/75/90", np.percentile(pk, [10, 25, 50, 75, 90]).round(1))
print("hi_sig", inf["hi_sig"], "depth_cut", inf.get("depth_cut"), "shape_cut", inf.get("shape_cut"),
      "depth_low", inf.get("depth_low"))
print("with a window blob nearby: %d, returned %d" % (hasb.sum(), ret.sum()))
for thr in (2, 3, 4, 5, 6.5, 8, 10, 15, 20):
    print("  peak>= %4.1f: %d true (%.0f%%); with blob %d; returned %d" % (thr, (pk >= thr).sum(), 100 * (pk >= thr).mean(),
                                                        (hasb & (pk >= thr)).sum(), (ret & (pk >= thr)).sum()))
# blobs: matched to a wanted particle?
if len(bxy):
    tolw = 0.5 * wd + 5
    hit = np.array([np.any(np.hypot(wxy[:, 0] - b[0], wxy[:, 1] - b[1]) <= tolw) for b in bxy])
    print("window blobs matched to a wanted particle:", hit.sum(), "of", len(bxy))
    for name, k in (("depth", 4), ("rho", 5), ("aspect", 3), ("d", 2), ("solidity", 6)):
        v = feat[:, k]
        print("  %s  matched pct10/50/90 %s | unmatched pct10/50/90 %s" % (
            name, np.percentile(v[hit], [10, 50, 90]).round(2) if hit.any() else None,
            np.percentile(v[~hit], [10, 50, 90]).round(2)))
# nearest other-class particles to unmatched blobs
others = np.array([[p["x_nm"] - ox, p["y_nm"] - oy] for p in allp])
od = np.array([p["equivalent_diameter_nm"] for p in allp])
if len(bxy):
    un = ~hit
    near = 0
    for b in bxy[un]:
        dd = np.hypot(others[:, 0] - b[0], others[:, 1] - b[1])
        j = np.argmin(dd)
        if dd[j] <= 0.5 * od[j] + 5:
            near += 1
    print("unmatched blobs sitting on an other-class true particle:", near, "of", un.sum())
# true wanted particles with no blob: what are they like
nob = ok & (stat[:, 1] == 0)
print("wanted w/o window blob: %d; their peak darkness pct 10/50/90 %s; d pct %s" % (
    nob.sum(), np.percentile(stat[nob, 0], [10, 50, 90]).round(1), np.percentile(stat[nob, 3], [10, 50, 90]).round(0)))
# window blobs that match a wanted particle but were not returned
if len(bxy):
    rr = np.array([np.any(np.hypot(rxy[:, 0] - b[0], rxy[:, 1] - b[1]) < 3) for b in bxy])
    print("window blobs returned:", rr.sum(), " matched&not returned:", (hit & ~rr).sum(), " unmatched&returned:", (~hit & rr).sum())
np.save(LAB + "l5_stat_%d.npy" % seed, stat)
