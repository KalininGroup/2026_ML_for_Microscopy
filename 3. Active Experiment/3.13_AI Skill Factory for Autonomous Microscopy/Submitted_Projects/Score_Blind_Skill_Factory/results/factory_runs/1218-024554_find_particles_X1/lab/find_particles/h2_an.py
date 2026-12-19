"""h2: tile-0 detections vs truth for a seed; list true wanted particles in tile 0 and what the detector sees there."""
import sys, pickle, math, importlib.util
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s2", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try2/skill.py")
s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)

seed = int(sys.argv[1])
D = pickle.load(open(LAB + "h1_%d.pkl" % seed, "rb"))
res = D["res"]; M = np.array(res["image_to_stage"]); px = res["pixel_nm"] * 1e-9
x0, y0 = res["x0y0"]
n = 1024
tile0 = D["preps"][0]
dets = s2._detect(tile0.astype(float), px)
print("seed", seed, D["params"], "n det tile0", len(dets))
T = D["T"]
lo, hi = D["params"]["size_nm"]; alo, ahi = D["params"]["aspect"]
def asp(p):
    s = p["size"]
    return s["L"] / s["d"] if "L" in s else 1.0
tp = []
for p in T:
    v = np.array([p["x"] - x0 * 1e9, p["y"] - y0 * 1e9])
    pix = v @ np.linalg.inv(M) / (px * 1e9) + (n - 1) / 2
    p["pix"] = pix
    p["asp"] = asp(p)
    p["want"] = lo <= p["eqd"] <= hi and alo <= p["asp"] <= ahi
inside = [p for p in T if 15 < p["pix"][0] < n - 15 and 15 < p["pix"][1] < n - 15]
print("true in tile0", len(inside), "wanted", sum(p["want"] for p in inside))
dpos = np.array([[d[0], d[1]] for d in dets])
rows = []
for p in inside:
    if not p["want"]:
        continue
    if len(dpos):
        dd = np.hypot(dpos[:, 0] - p["pix"][0], dpos[:, 1] - p["pix"][1])
        j = int(np.argmin(dd))
        near = dd[j] * px * 1e9
    else:
        j = -1; near = 1e9
    rows.append((p, j, near))
for p, j, near in rows[:40]:
    s = p["size"]
    desc = ("L%.0f d%.0f" % (s["L"], s["d"])) if "L" in s else ("a%.0f" % s["a"] if "a" in s else "d%.0f" % s["d"])
    if j >= 0 and near < 40:
        d = dets[j]
        print("%-6s %-14s eqd %5.1f asp %5.1f | pix (%.0f,%.0f) near %.0f nm: dA %.1f L %.1f W %.1f dark %.1f Lx %.0f Wx %.0f" % (p["shape"], desc, p["eqd"], p["asp"], p["pix"][0], p["pix"][1], near, d[2], d[3], d[4], d[5], d[6], d[7]))
    else:
        print("%-6s %-14s eqd %5.1f asp %5.1f | pix (%.0f,%.0f) NOT DETECTED (nearest %.0f nm)" % (p["shape"], desc, p["eqd"], p["asp"], p["pix"][0], p["pix"][1], near))
fig, ax = plt.subplots(1, 1, figsize=(11, 11))
ax.imshow(tile0, cmap="gray", vmin=-0.06, vmax=0.06)
for p in inside:
    if p["want"]:
        ax.add_patch(plt.Circle((p["pix"][1], p["pix"][0]), 0.5 * p["eqd"] / (px * 1e9) + 6, fill=False, color="lime", lw=0.8))
for d in dets:
    ax.plot(d[1], d[0], "r+", ms=4)
ax.set_xlim(0, 700); ax.set_ylim(700, 0)
plt.tight_layout(); plt.savefig(LAB + "h2_%d.png" % seed, dpi=80)
