import sys, math, pickle
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
import a4

seed = int(sys.argv[1])
rot_deg = float(sys.argv[2])
d, big, pix, cals = a4.load(seed)
params = d["params"]
x0n, y0n = d["truth"]["centre_nm"]
lit = big > 0.5 * float(np.median(big[1800:2300, 1800:2300]))
lit = ndi.binary_erosion(lit, structure=np.ones((3, 3)), iterations=40)
start_px, sc, ang = a4.mod._start_offset(big, pix, lit, cals[0], 2.93603396)
A, scs, Sg = a4.mod._axes(a4.mod._binn(big, 4), cals[1:3], 1000.0, pix * 4)
Q = a4.mod._orient(Sg)
c, s = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
R = np.array([[c, -s], [s, c]])
M = np.linalg.inv(R @ Q)           # offset nm -> full-frame px
c_img = a4._flat = None
cimg = a4.mod._flat(big, 60.0, lit)
sig = a4.mod._robust_sigma(cimg[lit][::7])
print("sigma contrast", sig)
lo, hi = params["size_nm"]
amin, amax = params["aspect"]
want = [p for p in d["particles"] if lo <= p["eqd"] <= hi and amin <= p["asp"] <= amax]
for sg in (1.0, 1.6, 3.0, 5.0):
    sm = ndi.gaussian_filter(cimg, sg)
    ss = a4.mod._robust_sigma(sm[lit][::7])
    deps = []
    for p in want:
        off = np.array([p["x"] - x0n, p["y"] - y0n])
        px = start_px + (M @ off) / pix
        cx, cy = int(round(px[0])), int(round(px[1]))
        rr = max(2, int(0.3 * p["eqd"] / pix))
        win = sm[cy - rr:cy + rr + 1, cx - rr:cx + rr + 1]
        deps.append(-win.min() / ss if win.size and 0 <= cx < 4096 and 0 <= cy < 4096 else np.nan)
    deps = np.array(deps)
    print("smooth", sg, "sigma_s %.4f" % ss, "depth/sigma pct (10,25,50,75,90):", np.nanpercentile(deps, [10, 25, 50, 75, 90]).round(1),
          "frac>4:", round(float(np.mean(deps > 4)), 2), "frac>6:", round(float(np.mean(deps > 6)), 2))
# contrast of the wanted cubes: mean relative contrast inside 0.3 eqd
vals = []
for p in want:
    off = np.array([p["x"] - x0n, p["y"] - y0n])
    px = start_px + (M @ off) / pix
    cx, cy = int(round(px[0])), int(round(px[1]))
    rr = max(2, int(0.3 * p["eqd"] / pix))
    win = cimg[cy - rr:cy + rr + 1, cx - rr:cx + rr + 1]
    vals.append(float(win.mean()))
print("mean contrast inside wanted particles pct:", np.percentile(vals, [10, 25, 50, 75, 90]).round(3))
