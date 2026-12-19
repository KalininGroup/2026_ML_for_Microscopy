import importlib.util, json, math, sys
import numpy as np
from scipy import ndimage as ndi
from skimage import measure
from factory.twin import bench
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
px = 2.93603396
tr = json.load(open(LAB + "out_157.json"))["truth"]
tcx, tcy = tr["centre_nm"][0] + tr["offset_nm"][0], tr["centre_nm"][1] + tr["offset_nm"][1]
ps = sk._particles("MgO_Au_ZnO_powder", tcx - 1500, tcy - 1500, tcx + 1500, tcy + 1500)
ang, fl = math.radians(84), -1
ca, sa = math.cos(ang), math.sin(ang)
def to_px(p):
    dx, dy = p["x_nm"] - tcx, p["y_nm"] - tcy
    u, v = ca * dx + sa * dy, -sa * dx + ca * dy
    return u / px + 511.5, fl * v / px + 511.5
want = []
for p in ps:
    if 20 <= p["equivalent_diameter_nm"] <= 60 and sk._aspect(p) <= 1.6:
        c, r = to_px(p)
        if 25 < c < 999 and 25 < r < 999:
            want.append((c, r, p["equivalent_diameter_nm"]))
print("wanted in image", len(want))


def energy_blobs(rel, s_lo, s_hi, sm_e, k, min_d_nm):
    bp = ndi.gaussian_filter(rel, s_lo) - ndi.gaussian_filter(rel, s_hi)
    E = ndi.gaussian_filter(bp ** 2, sm_e)
    m = np.median(E); s = 1.4826 * np.median(np.abs(E - m))
    mask = E > m + k * s
    mask = ndi.binary_closing(mask, iterations=2)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_opening(mask, iterations=1)
    lab, n = ndi.label(mask)
    out = []
    for rp in measure.regionprops(lab):
        d = 2 * math.sqrt(rp.area / math.pi) * px
        if d < min_d_nm:
            continue
        cy, cx = rp.centroid
        out.append((cx, cy, d, rp.axis_major_length / max(rp.axis_minor_length, 1e-3)))
    return out


def score(blobs, lo, hi):
    sel = [b for b in blobs if lo <= b[2] * 0.85 <= hi and b[3] <= 1.8 and 8 < b[0] < 1015 and 8 < b[1] < 1015]
    used, tp = set(), 0
    for (x, y, d, e) in sel:
        for i, (c, r, ed) in enumerate(want):
            if i not in used and math.hypot(c - x, r - y) * px <= 0.5 * ed + 5:
                used.add(i); tp += 1; break
    return len(sel), tp


for name in ("def_-1500", "def_-800", "def_0"):
    d = np.load(LAB + name + ".npy")
    rel = mod._flat(d)
    for (s_lo, s_hi, sm_e) in ((1.0, 2.5, 1.5), (1.5, 4.0, 2.0)):
        for k in (4, 6, 9):
            bl = energy_blobs(rel, s_lo, s_hi, sm_e, k, 8.0)
            n, tp = score(bl, 20, 60)
            print(name, (s_lo, s_hi, sm_e), "k", k, "blobs", len(bl), "selected", n, "tp", tp, "prec", round(tp / max(n, 1), 2), "recall", round(tp / len(want), 2))
