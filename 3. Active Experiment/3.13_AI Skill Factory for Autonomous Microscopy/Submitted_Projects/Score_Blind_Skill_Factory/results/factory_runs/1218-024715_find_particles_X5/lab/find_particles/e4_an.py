import json, math, sys
import numpy as np
from scipy import ndimage as ndi

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
seed = int(sys.argv[1])
J = json.load(open(LAB + f"e4_{seed}.json"))
ps = J["ps"]; tr = J["truth"]
tcx, tcy = tr["centre_nm"][0] + tr["offset_nm"][0], tr["centre_nm"][1] + tr["offset_nm"][1]
px = 2.9360339644


def flat(d):
    n = d.shape[0]
    f = 8
    small = d.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
    bg = ndi.median_filter(small, size=9, mode="nearest")
    bg = ndi.zoom(bg, f, order=1)
    return d / bg - 1.0


imgs = {k: np.load(LAB + f"e4_{seed}_{k}.npy") for k in ("a", "b", "b2", "c", "d", "e", "f")}
rel = {k: flat(v) for k, v in imgs.items()}
# fit axes using big particles on frame a
sm = ndi.gaussian_filter(rel["a"], 2.0)
big = [p for p in ps if p["equivalent_diameter_nm"] > 40]
best = None
for ang in np.arange(0, 360, 1.0):
    for fl in (1, -1):
        ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        sc = 0
        for p in big:
            dx, dy = p["x_nm"] - tcx, p["y_nm"] - tcy
            u, v = ca * dx + sa * dy, -sa * dx + ca * dy
            col, row = u / px + 511.5, fl * v / px + 511.5
            if 3 < col < 1020 and 3 < row < 1020:
                sc += sm[int(row), int(col)]
        if best is None or sc < best[0]:
            best = (sc, ang, fl)
print("seed", seed, "params", J["params"], "best axes", best)
_, ang, fl = best
ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
pos = []
for p in ps:
    dx, dy = p["x_nm"] - tcx, p["y_nm"] - tcy
    u, v = ca * dx + sa * dy, -sa * dx + ca * dy
    col, row = u / px + 511.5, fl * v / px + 511.5
    if 25 < col < 998 and 25 < row < 998:
        pos.append((col, row, 0.5 * p["equivalent_diameter_nm"] / px, p["material"], p["shape"], p["equivalent_diameter_nm"]))
print("n in image", len(pos))
wanted_lo, wanted_hi = J["params"]["size_nm"]
asp = J["params"]["aspect"]


def is_wanted(p):
    if asp[0] >= 3:
        return p[4] == "rod"
    return p[4] != "rod" and wanted_lo <= p[5] <= wanted_hi


for k in ("b", "b2", "c", "d", "e", "f", "a"):
    r = rel[k]
    hp = (r - ndi.gaussian_filter(r, 3)).std()
    print("--- frame", k, "std", round(r.std(), 4), "hp std", round(hp, 4))
print("b-b2 diff std/sqrt2 (pure shot noise, 1 s):", (rel["b"] - rel["b2"]).std() / math.sqrt(2))
print("corr b,b2 (smoothed s=1.5):", np.corrcoef(ndi.gaussian_filter(rel["b"], 1.5).ravel(), ndi.gaussian_filter(rel["b2"], 1.5).ravel())[0, 1])
print("corr b,c:", np.corrcoef(ndi.gaussian_filter(rel["b"], 1.5).ravel(), ndi.gaussian_filter(rel["c"], 1.5).ravel())[0, 1])
print("corr c,e:", np.corrcoef(ndi.gaussian_filter(rel["c"], 1.5).ravel(), ndi.gaussian_filter(rel["e"], 1.5).ravel())[0, 1])

rng = np.random.default_rng(1)
rp = [(int(rng.integers(30, 990)), int(rng.integers(30, 990))) for _ in range(400)]
for k in ("a", "b", "c", "e", "f"):
    r = rel[k]
    out = {}
    for sel_name, sel in (("wanted", [p for p in pos if is_wanted(p)]),):
        cs = []
        zs = []
        for col, row, rad, mat, sh, ed in sel:
            R = max(rad, 1.5)
            rr = int(R + 4)
            r0, c0 = int(round(row)), int(round(col))
            sub = r[r0 - rr:r0 + rr + 1, c0 - rr:c0 + rr + 1]
            Y, X = np.mgrid[-rr:rr + 1, -rr:rr + 1]
            m = (Y ** 2 + X ** 2) <= (0.8 * R) ** 2
            ring = ((Y ** 2 + X ** 2) > (R + 1.5) ** 2) & ((Y ** 2 + X ** 2) <= (R + 3.5) ** 2)
            cs.append((mat, float(sub[ring].mean() - sub[m].mean()), int(m.sum()), ed))
        for mat in ("MgO", "Au", "ZnO"):
            c = [x[1] for x in cs if x[0] == mat]
            if c:
                print(k, "wanted", mat, "n", len(c), "median contrast %", round(100 * float(np.median(c)), 2), "p25/p75", np.round(100 * np.percentile(c, [25, 75]), 2))
    # null std at a few radii
    for R in (2.0, 3.5, 6.0):
        z = []
        for r0, c0 in rp:
            rr = int(R + 4)
            sub = r[r0 - rr:r0 + rr + 1, c0 - rr:c0 + rr + 1]
            Y, X = np.mgrid[-rr:rr + 1, -rr:rr + 1]
            m = (Y ** 2 + X ** 2) <= (0.8 * R) ** 2
            ring = ((Y ** 2 + X ** 2) > (R + 1.5) ** 2) & ((Y ** 2 + X ** 2) <= (R + 3.5) ** 2)
            z.append(sub[ring].mean() - sub[m].mean())
        print(k, "null std % at R", R, round(100 * float(np.std(z)), 3))
