import json, sys, math
import numpy as np
from scipy import ndimage as ndi

LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1])
z = np.load(LAB + "seed%d.npz" % seed, allow_pickle=True)
imgs = list(z["imgs"]); px = z["px"]; truth = json.loads(str(z["truth"])); params = json.loads(str(z["params"]))
out = json.loads(str(z["out"]))
print(params, [im.shape for im in imgs])
print({k: out[k] for k in ("G_matrix", "G_matrix_refit", "rotation_deg", "rotation_deg_refit") if k in out})
x0, y0 = [float(v) for v in z["centre"]]
print("centre", x0, y0, "offset", z["offset"])
# first 1024 image
idx = [i for i, im in enumerate(imgs) if im.shape[0] >= 1024]
print("1024 idx", idx)
i0 = idx[0]
a = imgs[i0]; pxt = px[i0]
print("px", pxt, "mean", a.mean(), "median", np.median(a), "std", a.std())
# noise estimate by differences of neighbouring pixels
dd = (a[:, 1:] - a[:, :-1])
print("pixel noise (nn diff /sqrt2)", 1.4826 * np.median(np.abs(dd - np.median(dd))) / math.sqrt(2), "poisson expect", math.sqrt(np.median(a)))
G = np.array(out.get("G_matrix_refit", out["G_matrix"]))
pose = np.array(out["tile_poses_nm"][0])
print("pose0", pose, "tile order cells")
H = a.shape[0]; c0 = (H - 1) / 2
# smooth + flat normalise
bg = ndi.gaussian_filter(a, 40)
r = a / bg - 1
rows = []
for p in truth:
    X = np.array([p["x"], p["y"]])
    q = G @ (X - pose)
    col = c0 + q[0] / pxt; row = c0 + q[1] / pxt
    if 30 < col < H - 30 and 30 < row < H - 30:
        rows.append((p["d"], p["asp"], row, col, p["shape"]))
print("truth in tile", len(rows))
# contrast: mean of r in disc of radius d/4 around centre vs noise
rs = ndi.gaussian_filter(r, 1.0)
sig_s = 1.4826 * np.median(np.abs(rs - np.median(rs)))
print("sigma smoothed(1px)", sig_s, "sigma raw", 1.4826 * np.median(np.abs(r - np.median(r))))
import collections
byd = collections.defaultdict(list)
for d, asp, row, col, sh in rows:
    # best nearby value (allow 2px misregistration)
    ri, ci = int(round(row)), int(round(col))
    w = rs[ri - 3:ri + 4, ci - 3:ci + 4]
    byd[(sh, round(d / 10) * 10)].append(w.min() / sig_s)
for k in sorted(byd):
    v = np.array(byd[k])
    print(k, "n", len(v), "min-in-7x7 / sigma: median %.1f  p10 %.1f p90 %.1f" % (np.median(v), np.percentile(v, 10), np.percentile(v, 90)))
# reference: random positions
rng = np.random.default_rng(0)
vals = []
for _ in range(2000):
    ri, ci = rng.integers(30, H - 30, 2)
    vals.append(rs[ri - 3:ri + 4, ci - 3:ci + 4].min() / sig_s)
print("random 7x7 min / sigma: median %.1f p10 %.1f p90 %.1f" % (np.median(vals), np.percentile(vals, 10), np.percentile(vals, 90)))
# raw particle mean contrast: average image stack at positions of d in [30,60]
for lo_, hi_ in ((10, 20), (20, 40), (40, 80)):
    st = []
    for d, asp, row, col, sh in rows:
        if lo_ <= d < hi_ and asp < 1.6:
            ri, ci = int(round(row)), int(round(col))
            st.append(r[ri - 12:ri + 13, ci - 12:ci + 13])
    if st:
        s = np.mean(st, axis=0)
        print("stack d", lo_, hi_, "n", len(st), "centre mean contrast %.4f" % s[10:15, 10:15].mean(), "ring mean %.4f" % (s[0:3].mean()), "profile", np.round(s[12, ::2], 3))
