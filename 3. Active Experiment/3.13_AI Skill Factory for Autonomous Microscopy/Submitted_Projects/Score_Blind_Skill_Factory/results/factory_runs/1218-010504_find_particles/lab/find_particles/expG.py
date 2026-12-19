"""Seed 126: start tile vs ground truth. What contrast do the true particles have, and which are detected?"""
import importlib.util, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-010504_find_particles/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill", "results/factory_runs/1218-010504_find_particles/loop1/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 126
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    m.optics.intensity = float(m.optics.intensity) + 0.03 * 14   # ~ the skill's ladder result (0.577)
    d, px_nm = mod._acq(m, 1024, 0.48)
    ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]; cx, cy = cx + ox, cy + oy
    allp = sk._particles("MgO_Au_ZnO_powder", cx - 1500, cy - 1500, cx + 1500, cy + 1500)
rel, bg, valid = mod._prep(d)
lo = params["size_nm"][0]
dl, sig = mod._detect(rel, valid, px_nm, lo)
print("seed", seed, params, "px", px_nm, "sigma(smoothed)", sig, "n detected", len(dl), "n true in tile", len(allp))
A = np.array([[0.1087, 0.9941], [0.9941, -0.1087]])
n = 1024
rs = ndi.gaussian_filter(rel, 1.0 if lo / px_nm < 12 else 1.5)
rows = []
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
ax[0].imshow(rel, cmap="gray", vmin=-0.2, vmax=0.1)
ax[1].imshow(rs, cmap="gray", vmin=-0.2, vmax=0.1)
for p in allp:
    g = np.array([p["x_nm"] - cx, p["y_nm"] - cy])
    u = A.T @ g
    col, row = (n - 1) / 2 + u[0] / px_nm, (n - 1) / 2 + u[1] / px_nm
    D = p["equivalent_diameter_nm"]
    if not (10 < col < n - 10 and 10 < row < n - 10):
        continue
    r = max(1.0, D / 2 / px_nm)
    yy, xx = np.ogrid[:n, :n]
    disc = (yy - row) ** 2 + (xx - col) ** 2 <= r * r
    c = float(rs[disc].mean()) / sig
    mn = float(rs[disc].min()) / sig
    # detected?
    det = any(np.hypot(dd["x"] / px_nm + (n - 1) / 2 - col, dd["y"] / px_nm + (n - 1) / 2 - row) < max(3.0, r) for dd in dl)
    rows.append((D, sk._aspect(p), c, mn, det, p["material"] if "material" in p else p.get("kind", "?")))
    for a in ax:
        a.add_patch(plt.Circle((col, row), r + 3, fill=False, color="lime" if det else "red", lw=0.8))
plt.savefig(LAB + "tile_%d.png" % seed, dpi=60)
R = [(r[0], r[1], r[2], r[3], r[4]) for r in rows]
R = np.array(R, dtype=float)
print("true particles in tile:", len(R), " keys of a particle:", list(allp[0].keys()))
for dlo, dhi in [(0, 15), (15, 25), (25, 40), (40, 70), (70, 200)]:
    s = (R[:, 0] >= dlo) & (R[:, 0] < dhi)
    if s.sum():
        print("D [%d,%d): n=%d  mean-contrast/sigma median %.1f (p10 %.1f)  min/sigma median %.1f  detected %.2f" % (
            dlo, dhi, s.sum(), np.median(R[s, 2]), np.percentile(R[s, 2], 10), np.median(R[s, 3]), R[s, 4].mean()))
print("materials:", {k: sum(1 for r in rows if r[5] == k) for k in set(r[5] for r in rows)})
print("rel contrast percentiles (1,5,50):", np.percentile(rel[valid], [1, 5, 50]).round(3))
