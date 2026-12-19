"""Offline diagnosis on saved survey frames: where do the false positives of v6 lie (hole rim? other class? nothing),
and how dark are the true wanted particles?"""
import math
import pickle
import sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, "<repo>/lab_dummy")
import importlib.util

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
R = "<repo>/results/factory_runs/1218-025632_find_particles_X8/loop3/find_particles/"
spec = importlib.util.spec_from_file_location("v6", R + "try1/skill.py")
v6 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v6)


def aspect(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


for seed in [int(s) for s in sys.argv[1:]]:
    D = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
    img, px, par = D["survey"], D["px"], D["params"]
    res = D["res"]
    P = np.array(res["axes_matrix_P"])
    Xc = np.array(res.get("mag_offset_nm", [0, 0]))
    ox, oy = D["offset"]
    cx0, cy0 = D["truth"]["centre_nm"]
    cx, cy = D["centre"]
    n = img.shape[0]
    dmin, dmax = par["size_nm"]
    want_rods = par["aspect"][0] >= 2.0
    # true particles -> pixel coords
    parts = D["particles"]
    pix = []
    for p in parts:
        X = np.array([p["x_nm"] - cx, p["y_nm"] - cy]) - 0  # true offset from centre = X + Xc ... see t4_truth
        Xs = X + Xc
        q = -(P @ Xs) / px
        pix.append((q[0] + (n - 1) / 2.0, q[1] + (n - 1) / 2.0))
    pix = np.array(pix)
    d_all = np.array([p["equivalent_diameter_nm"] for p in parts])
    a_all = np.array([aspect(p) for p in parts])
    pop = [p["population"] for p in parts]
    wanted = (d_all >= dmin) & (d_all <= dmax) & (a_all >= par["aspect"][0]) & (a_all <= par["aspect"][1])
    print("seed", seed, par, "n all", len(parts), "wanted", int(wanted.sum()), "px", px, "n", n)
    # darkness map as in the detector
    sg = float(np.clip(0.2 * dmin / px, 1.0, 3.0))
    sb = float(np.clip(0.6 * dmax / px, 8.0, 40.0))
    g, mad = v6._contrast(img, ndi.gaussian_filter(img, sb), sg)
    w = ~ndi.binary_dilation(g / mad < -3.0, iterations=3)
    bg = ndi.gaussian_filter(img * w, sb) / np.maximum(ndi.gaussian_filter(w.astype(float), sb), 1e-3)
    g, mad = v6._contrast(img, bg, sg)
    dark = -g / mad
    # per true particle: max darkness within radius
    rr = np.maximum(0.5 * d_all / px, 2.0)
    mx = np.full(len(parts), np.nan)
    for i, (r, c) in enumerate(pix):
        r0, c0 = int(round(r)), int(round(c))
        R_ = int(math.ceil(rr[i])) + 1
        if r0 - R_ < 0 or c0 - R_ < 0 or r0 + R_ >= n or c0 + R_ >= n:
            continue
        mx[i] = dark[r0 - R_:r0 + R_ + 1, c0 - R_:c0 + R_ + 1].max()
    wm = mx[wanted & ~np.isnan(mx)]
    print(" wanted darkness (sigma) percentiles 10/25/50/75/90:", np.round(np.percentile(wm, [10, 25, 50, 75, 90]), 1),
          " frac>4:", round(float(np.mean(wm > 4)), 2), ">6.5:", round(float(np.mean(wm > 6.5)), 2), ">10", round(float(np.mean(wm > 10)), 2))
    # null: random sites
    rng = np.random.default_rng(1)
    rs = rng.integers(60, n - 60, size=(3000, 2))
    allr = np.maximum(0.5 * np.median(d_all[wanted]) / px, 2.0)
    R_ = int(math.ceil(allr)) + 1
    nm = []
    for r, c in rs:
        if np.min(np.hypot(pix[:, 0] - r, pix[:, 1] - c)) < 4 * R_:
            continue
        nm.append(dark[r - R_:r + R_ + 1, c - R_:c + R_ + 1].max())
    nm = np.array(nm)
    print(" null max-darkness percentiles 50/90/99:", np.round(np.percentile(nm, [50, 90, 99]), 1))
    # returned objects: classify
    objs, nall, mad2, inf = v6._detect(img, px, dmin, dmax, want_rods, 0.85 * par["aspect"][0] if want_rods else max(1.7, 1.1 * par["aspect"][1]))
    print(" detector: n wanted class", len(objs), "hi_sig", inf.get("hi_sig"), "depth_cut", inf.get("depth_cut"), "hole_px_frac", inf.get("hole_px_frac"))
    cls = {"tp": 0, "other_class_particle": 0, "nothing": 0}
    cls_nothing_pos = []
    for (cr, cc, d, asp) in objs:
        dd = np.hypot(pix[:, 0] - cr, pix[:, 1] - cc) * px
        j = int(np.argmin(dd))
        tol = 0.5 * d_all[j] + 5
        if dd[j] <= tol and wanted[j]:
            cls["tp"] += 1
        elif dd[j] <= tol + 10:
            cls["other_class_particle"] += 1
        else:
            cls["nothing"] += 1
            cls_nothing_pos.append((cr, cc))
    print(" returned classification:", cls)
    # large bright plateau mask at micron scale
    b = 16
    nb = img[: (n // b) * b, : (n // b) * b].reshape(n // b, b, n // b, b).mean(axis=(1, 3))
    med = np.median(nb)
    mad_b = 1.4826 * np.median(np.abs(nb - med))
    print(" binned16 frame: mad %.4f; frac > med+5mad: %.4f ; frac > med+3 mad: %.4f; frac < med-5 mad %.4f" % (
        mad_b / med, np.mean(nb > med + 5 * mad_b), np.mean(nb > med + 3 * mad_b), np.mean(nb < med - 5 * mad_b)))
    # fraction of 'nothing' objects within 150 nm + 0.4dmax of a bright plateau (smoothed sigma 1 um)
    sm = ndi.gaussian_filter(img, 150.0 / px)
    sm = ndi.zoom(_ := sm[::8, ::8], 1.0)
    medp = np.median(sm)
    madp = 1.4826 * np.median(np.abs(sm - medp))
    hole = sm > medp + 4 * madp
    lab, k = ndi.label(hole)
    ar = np.bincount(lab.ravel())[1:] * (8 * px) ** 2 / 1e6 if k else []
    print(" holes (4 mad on 150 nm smoothing): n", k, "areas um2", np.round(np.sort(ar)[::-1][:8], 2) if k else None, "hole frac %.3f" % hole.mean())
    big = np.isin(lab, np.where(np.asarray(ar) > 0.05)[0] + 1) if k else np.zeros_like(hole)
    dist = ndi.distance_transform_edt(~big) * 8 * px if big.any() else None
    if dist is not None:
        def dh(r, c):
            return dist[min(int(r // 8), dist.shape[0] - 1), min(int(c // 8), dist.shape[1] - 1)]
        tp_d, no_d = [], []
        for (cr, cc, d, asp) in objs:
            dd = np.hypot(pix[:, 0] - cr, pix[:, 1] - cc) * px
            j = int(np.argmin(dd))
            ok_ = dd[j] <= 0.5 * d_all[j] + 5 and wanted[j]
            (tp_d if ok_ else no_d).append(dh(cr, cc))
        tp_d, no_d = np.array(tp_d), np.array(no_d)
        for thr in (0, 100, 200, 300, 500):
            print("  dist to bright plateau <= %d nm: tp %d / %d, fp %d / %d" % (thr, int((tp_d <= thr).sum()), len(tp_d), int((no_d <= thr).sum()), len(no_d)))
