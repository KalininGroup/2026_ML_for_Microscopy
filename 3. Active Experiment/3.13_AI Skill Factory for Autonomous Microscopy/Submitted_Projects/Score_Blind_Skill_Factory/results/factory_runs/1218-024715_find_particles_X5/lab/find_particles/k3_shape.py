"""Which blob feature separates rods (aspect>=3) from compact particles? Uses the k1 frames + truth."""
import importlib.util, json, sys, math, collections
import numpy as np
from scipy import ndimage as ndi

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])


def shape_feats(rel, x, y, px, sig_hp_px=4.0, sig_en_px=1.0, half=14):
    """Second-moment shape of the fringe energy around (x, y) with a small energy window; returns dict."""
    h, w = rel.shape
    hp = rel - ndi.gaussian_filter(rel, sig_hp_px)
    en = ndi.gaussian_filter(hp ** 2, sig_en_px)
    return en


rows = []
for seed in (363, 374, 58):
    D = json.load(open(LAB + f"k1_{seed}.json")); px = D["px"]
    d = np.load(LAB + f"k1_{seed}_a.npy"); rel = mod._flat(d)
    hp = rel - ndi.gaussian_filter(rel, 4.0)
    en1 = ndi.gaussian_filter(hp ** 2, 1.0)
    bg = float(np.median(en1))
    # structure-tensor coherence of hp image
    gy, gx = np.gradient(ndi.gaussian_filter(rel, 1.0))
    jxx, jyy, jxy = gx * gx, gy * gy, gx * gy
    for g in D["gt"]:
        v = ROT.T @ np.array([g["dx"], g["dy"]]); cx, cy = 511.5 + v[0] / px, 511.5 + v[1] / px
        if not (30 < cx < 994 and 30 < cy < 994):
            continue
        r = 14
        x0, x1, y0, y1 = int(cx) - r, int(cx) + r + 1, int(cy) - r, int(cy) + r + 1
        loc = en1[y0:y1, x0:x1] - bg
        loc = np.clip(loc, 0, None)
        # keep only energy above half of its max (own footprint) and connected to the centre
        if loc.max() <= 0:
            continue
        msk = loc > 0.25 * loc.max()
        lab, n = ndi.label(msk)
        c = lab[r, r] if lab[r, r] > 0 else (np.argmax(ndi.sum(loc, lab, range(1, n + 1))) + 1 if n else 0)
        if c == 0:
            continue
        msk = lab == c
        yy, xx = np.nonzero(msk)
        wt = loc[msk]
        mx, my = np.average(xx, weights=wt), np.average(yy, weights=wt)
        cxx = np.average((xx - mx) ** 2, weights=wt); cyy = np.average((yy - my) ** 2, weights=wt)
        cxy = np.average((xx - mx) * (yy - my), weights=wt)
        ev = np.linalg.eigvalsh(np.array([[cxx, cxy], [cxy, cyy]]))
        el_w = math.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6))
        # blur-corrected (subtract sigma^2 of energy window 1 px + 1px fringe)
        el_dc = math.sqrt(max(ev[1] - 1.5, 0.3) / max(ev[0] - 1.5, 0.3))
        # structure tensor in window
        sl = (slice(y0, y1), slice(x0, x1))
        J = np.array([[jxx[sl].sum(), jxy[sl].sum()], [jxy[sl].sum(), jyy[sl].sum()]])
        e2 = np.linalg.eigvalsh(J)
        coh = (e2[1] - e2[0]) / max(e2[1] + e2[0], 1e-12)
        rows.append((seed, g["raw"]["population"], g["d"], g["asp"], msk.sum(), el_w, el_dc, coh, float(loc.max() / max(bg, 1e-9))))
rows_a = np.array([(r[2], r[3], r[4], r[5], r[6], r[7], r[8]) for r in rows])
pops = np.array([r[1] for r in rows])
print("n", len(rows))
for p in ("MgO cube", "Au sphere", "ZnO rod"):
    s = pops == p
    for name, k in (("area", 2), ("elong_w", 3), ("elong_dc", 4), ("coh", 5), ("peak/bg", 6)):
        print("%-10s %-9s pct10/50/90 %s" % (p, name, np.round(np.percentile(rows_a[s, k], [10, 50, 90]), 2)))
# rods by aspect
asp = rows_a[:, 1]
for lo, hi in ((3, 6), (6, 12), (12, 60)):
    s = (pops == "ZnO rod") & (asp >= lo) & (asp < hi)
    if s.sum():
        print("rod aspect %d-%d n=%d elong_w %s elong_dc %s coh %s d %s" % (lo, hi, s.sum(), np.round(np.percentile(rows_a[s, 3], [10, 50, 90]), 2),
              np.round(np.percentile(rows_a[s, 4], [10, 50, 90]), 2), np.round(np.percentile(rows_a[s, 5], [10, 50, 90]), 2), np.round(np.percentile(rows_a[s, 0], [10, 50, 90]), 1)))
# separability: best threshold on each feature for compact vs rod (aspect>=3 and d in 10-120)
comp = pops != "ZnO rod"
for name, k in (("elong_w", 3), ("elong_dc", 4), ("coh", 5)):
    best = None
    for t in np.linspace(rows_a[:, k].min(), rows_a[:, k].max(), 60):
        acc = 0.5 * ((rows_a[comp, k] < t).mean() + (rows_a[~comp, k] >= t).mean())
        if best is None or acc > best[0]:
            best = (acc, t, (rows_a[comp, k] < t).mean(), (rows_a[~comp, k] >= t).mean())
    print(name, "balanced acc %.3f at %.2f (compact kept %.2f, rods kept %.2f)" % best)
# existing detector for comparison
