import sys, json, math, importlib.util
import numpy as np
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_t2", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = 175
d = json.load(open(LAB + "exp22_last_s%d.json" % seed))
P = d["objects"]["particles"]
cx, cy = d["centre_nm"]; px = d["px_nm"]; n = d["n"]
o = json.load(open(LAB + "ana21_orient_s%d.json" % seed))
M = np.array(o["M"]); sr, sc = o["shift"]
im = np.load(LAB + "exp22_full_s%d.npy" % seed).astype(float)
dets, sig, npk = mod._detect(im, px, 40.0, 120.0)
c = mod._flat(im)
cs = ndi.gaussian_filter(c, 1.0)


def aspect(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


xs = np.array([p["x_nm"] for p in P]); ys = np.array([p["y_nm"] for p in P])
deq = np.array([p["equivalent_diameter_nm"] for p in P]); asps = np.array([aspect(p) for p in P])
pops = np.array([p["population"] for p in P])
dx = (xs - cx) / px; dy = (ys - cy) / px
col = M[0, 0] * dx + M[0, 1] * dy + n / 2 + sc
row = M[1, 0] * dx + M[1, 1] * dy + n / 2 + sr
wanted = (deq >= 40) & (deq <= 120) & (asps >= 1.0) & (asps <= 1.6)


def r50(cimg, col0, row0, r_max_px, r_init_px, frac=0.5, integ=False):
    R = int(r_max_px) + 2
    r0, c0 = int(round(row0)), int(round(col0))
    if r0 - R < 0 or c0 - R < 0 or r0 + R >= n or c0 + R >= n:
        return None
    sub = cimg[r0 - R:r0 + R + 1, c0 - R:c0 + R + 1]
    g = np.hypot(*np.mgrid[-R:R + 1, -R:R + 1])
    nb = R + 1
    idx = np.minimum(g.astype(int), nb - 1)
    prof = np.bincount(idx.ravel(), sub.ravel(), nb) / np.maximum(np.bincount(idx.ravel(), minlength=nb), 1)
    R_est = max(r_init_px, 2.0)
    for _ in range(3):
        core = g <= max(0.5 * R_est, 1.2)
        plat = sub[core].mean()
        if plat >= 0:
            return None
        half = frac * plat
        above = prof > half
        k = None
        for j in range(1, nb):
            if above[j] and (j + 1 >= nb or above[j + 1]):
                k = j
                break
        if k is None:
            return None
        p0, p1 = prof[k - 1], prof[k]
        t = (half - p0) / (p1 - p0) if p1 != p0 else 0.0
        R_est = (k - 1 + 0.5) + t
    if integ:
        core = g <= max(0.5 * R_est, 1.2)
        plat = np.median(sub[core])
        ring = (g >= 2.2 * R_est) & (g <= min(3.0 * R_est, R))
        bgv = sub[ring].mean() if ring.any() else 0.0
        a = ((sub[g <= 2.2 * R_est] - bgv).sum()) / (plat - bgv)
        return math.sqrt(max(a, 0.0) / math.pi)
    return R_est


def run_variant(frac, integ):
    rows = []
    for dd in dets:
        if dd["edge"]:
            continue
        dist = np.hypot(col - dd["col"], row - dd["row"]) * px
        j = np.where(dist <= 0.5 * deq + 5)[0]
        lab = "none"; t = np.nan
        if len(j):
            jj = j[np.argmin(dist[j])]
            lab = "W" if wanted[jj] else pops[jj][:2]
            t = deq[jj]
        R = r50(cs, dd["col"], dd["row"], 60 / px + 6, 0.5 * dd["d_area"] / px, frac, integ)
        rows.append((lab, t, dd, R))
    print("variant frac=%.2f integ=%s" % (frac, integ))
    for lo_, hi_ in ((0, 30), (30, 40), (40, 50), (50, 70)):
        s_ = [r for r in rows if r[0] in ("W", "Mg") and lo_ <= r[1] < hi_ and r[3] is not None]
        if s_:
            e = np.array([2 * r[3] * px * 1.1 for r in s_])
            print("  true %d-%d n=%d est median %.1f p10 %.1f p90 %.1f" % (lo_, hi_, len(s_), np.median(e), np.percentile(e, 10), np.percentile(e, 90)))
    nw = int((wanted & (col > 30) & (col < n - 30) & (row > 30) & (row < n - 30)).sum())
    best = None
    for thr in np.arange(30, 56, 2.0):
        sel = [r for r in rows if r[3] is not None and thr <= 2 * r[3] * px * 1.1 <= 120 and r[2]["aspect"] <= 2.0 and r[2]["z"] < -5]
        tpw = sum(1 for r in sel if r[0] == "W")
        pr, rc = tpw / max(len(sel), 1), tpw / nw
        f1 = 2 * pr * rc / max(pr + rc, 1e-9)
        if best is None or f1 > best[0]:
            best = (f1, thr, len(sel), tpw, pr, rc)
    print("  best F1 %.2f at lo=%.0f sel %d W %d prec %.2f rec %.2f" % best)


for frac, integ in ((0.5, False), (0.35, False), (0.25, False), (0.5, True)):
    run_variant(frac, integ)
