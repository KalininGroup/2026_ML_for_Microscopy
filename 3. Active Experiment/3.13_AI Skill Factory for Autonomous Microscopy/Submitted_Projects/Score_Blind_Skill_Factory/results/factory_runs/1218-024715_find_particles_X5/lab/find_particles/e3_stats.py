import json, math, sys, collections
import numpy as np
from scipy import ndimage as ndi

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 157
ang, fl = float(sys.argv[2]) if len(sys.argv) > 2 else 84.0, int(sys.argv[3]) if len(sys.argv) > 3 else -1
J = json.load(open(LAB + f"e3_{seed}.json"))
ps = J["ps"]
tr = J["truth"]
tcx, tcy = tr["centre_nm"][0] + tr["offset_nm"][0], tr["centre_nm"][1] + tr["offset_nm"][1]
px = 2.9360339644
ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))


def flat(d):
    n = d.shape[0]
    f = 8
    small = d.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
    bg = ndi.median_filter(small, size=9, mode="nearest")
    bg = ndi.zoom(bg, f, order=1)
    return d / bg - 1.0


yy, xx = np.mgrid[0:1024, 0:1024]
for dfn in (0, -1500):
    rel = flat(np.load(LAB + f"e3_{seed}_{dfn}.npy"))
    print("=== defocus", dfn, "pixel std", rel.std(), "robust", 1.4826 * np.median(np.abs(rel - np.median(rel))))
    # pixel noise: high-pass std
    hp = rel - ndi.gaussian_filter(rel, 3)
    print("hp std", hp.std())
    rows = []
    for p in ps:
        dx, dy = p["x_nm"] - tcx, p["y_nm"] - tcy
        u, v = ca * dx + sa * dy, -sa * dx + ca * dy
        col, row = u / px + 511.5, fl * v / px + 511.5
        r = 0.5 * p["equivalent_diameter_nm"] / px
        if 25 < col < 998 and 25 < row < 998:
            R = max(r, 1.0)
            rr = int(R + 3)
            r0, c0 = int(round(row)), int(round(col))
            sub = rel[r0 - rr:r0 + rr + 1, c0 - rr:c0 + rr + 1]
            Y, X = np.mgrid[-rr:rr + 1, -rr:rr + 1]
            m = (Y ** 2 + X ** 2) <= (0.8 * R) ** 2
            ring = ((Y ** 2 + X ** 2) > (R + 1.5) ** 2) & ((Y ** 2 + X ** 2) <= (R + 3) ** 2)
            n = max(int(m.sum()), 1)
            contrast = float(sub[ring].mean() - sub[m].mean()) if ring.any() else 0.0
            rows.append((p["material"], p["shape"], p["equivalent_diameter_nm"], contrast, n))
    for mat in ("MgO", "Au", "ZnO"):
        for lo, hi in ((0, 10), (10, 20), (20, 40), (40, 60), (60, 200)):
            sel = [r for r in rows if r[0] == mat and lo <= r[2] < hi]
            if not sel:
                continue
            c = np.array([r[3] for r in sel]); n = np.array([r[4] for r in sel])
            print(mat, lo, hi, "n", len(sel), "contrast pct(10,50,90) %", np.round(100 * np.percentile(c, [10, 50, 90]), 2),
                  "median npx", int(np.median(n)), "median z vs 1.1%/px", round(float(np.median(c * np.sqrt(n) / 0.011)), 2))
    # null: random positions
    rng = np.random.default_rng(1)
    zs = []
    for _ in range(300):
        r0, c0 = rng.integers(30, 990, 2)
        R = 5.0
        rr = 9
        sub = rel[r0 - rr:r0 + rr + 1, c0 - rr:c0 + rr + 1]
        Y, X = np.mgrid[-rr:rr + 1, -rr:rr + 1]
        m = (Y ** 2 + X ** 2) <= (0.8 * R) ** 2
        ring = ((Y ** 2 + X ** 2) > (R + 1.5) ** 2) & ((Y ** 2 + X ** 2) <= (R + 3) ** 2)
        zs.append(sub[ring].mean() - sub[m].mean())
    print("null contrast (R=5px) std %", 100 * np.std(zs))
