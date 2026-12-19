import sys, pickle, math
import numpy as np
from scipy import ndimage as ndi
OUT = "results/factory_runs/1218-024634_find_particles_X3/lab/find_particles/"
seed = int(sys.argv[1]); off = float(sys.argv[2])
d = pickle.load(open(OUT + "df_seed%d.pkl" % seed, "rb"))
e = pickle.load(open(OUT + "exp1_seed%d.pkl" % seed, "rb"))   # skill frame info (tile 0 geometry)
import importlib.util
spec = importlib.util.spec_from_file_location("t1", "results/factory_runs/1218-024634_find_particles_X3/loop1/find_particles/try1/skill.py")
t1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t1)
tiles = [dict(ij=ij, x=x.astype(np.float64)) for ij, x in e["tiles"]]
x0, y0 = e["x0y0"]
r = t1._analyse(tiles, e["px"], 1024, x0, y0, e["params"]["size_nm"], e["params"]["aspect"], debug=False)
M = np.array(r["image_to_stage"])      # = Rimg.T ; v = Rimg @ (pr, pc)
Rimg = M.T
ser = {s["off"]: s for s in d["series"]}[off]
img = ser["img"].astype(np.float64); px = ser["px"] * 1e9
x = img / np.maximum(ndi.gaussian_filter(img, 40), 1e-9) - 1
ox, oy = e["ox"], e["oy"]
n = 1024
rods = []
for p in e["allp"]:
    if p["shape"] != "rod":
        continue
    v = np.array([p["x_nm"] - ox - x0 * 1e9, p["y_nm"] - oy - y0 * 1e9])
    pr, pc = Rimg.T @ v / px
    r_, c_ = pr + (n - 1) / 2, pc + (n - 1) / 2
    if 70 < r_ < n - 70 and 70 < c_ < n - 70:
        rods.append((p, r_, c_))
print(len(rods), "rods inside tile 0")
sig = x.std()
profs = []
for p, r_, c_ in rods[:60]:
    r0, c0 = int(round(r_)), int(round(c_))
    w = x[r0 - 45:r0 + 46, c0 - 45:c0 + 46]
    ws = ndi.gaussian_filter(w, 1.0)
    dark = ws < -0.04
    lab, nl = ndi.label(dark)
    k = lab[45, 45]
    if k == 0:
        continue
    rr, cc = np.nonzero(lab == k)
    if len(rr) < 20:
        continue
    cov = np.cov(np.vstack([rr - rr.mean(), cc - cc.mean()]))
    ev, evec = np.linalg.eigh(cov)
    ax_l = evec[:, 1]; ax_w = evec[:, 0]
    L_true = p["size_nm"]["L"]; d_true = p["size_nm"]["d"]
    # sample profile across the width, averaged within the central 50% of the true length along the axis
    t = np.arange(-30, 31)
    s = np.linspace(-0.25 * L_true / px, 0.25 * L_true / px, 9)
    prof = np.zeros(len(t))
    for sv in s:
        rr_ = 45 + sv * ax_l[0] + t * ax_w[0]
        cc_ = 45 + sv * ax_l[1] + t * ax_w[1]
        prof += ndi.map_coordinates(w, [rr_, cc_], order=1)
    prof /= len(s)
    # also along the length through center
    tl = np.arange(-45, 46)
    lp = ndi.map_coordinates(w, [45 + tl * ax_l[0], 45 + tl * ax_l[1]], order=1)
    profs.append((d_true / px, L_true / px, prof, lp))
    if len(profs) <= 6:
        print("rod d=%.1f nm (%.1f px) L=%.1f nm (%.1f px)" % (d_true, d_true / px, L_true, L_true / px))
        print(" width profile (px -15..15):", np.round(prof[15:46], 3))
# average profile by d bins
print("mean norm profile: position in units of true d, intensity")
allprof = np.array([p[2] for p in profs]); dd = np.array([p[0] for p in profs])
for lo, hi in ((3, 5), (5, 7), (7, 12)):
    sel = (dd >= lo) & (dd < hi)
    if sel.sum():
        print("d px in [%d,%d): n=%d, d mean %.1f px" % (lo, hi, sel.sum(), dd[sel].mean()))
        print(np.round(allprof[sel].mean(0)[15:46], 3))
