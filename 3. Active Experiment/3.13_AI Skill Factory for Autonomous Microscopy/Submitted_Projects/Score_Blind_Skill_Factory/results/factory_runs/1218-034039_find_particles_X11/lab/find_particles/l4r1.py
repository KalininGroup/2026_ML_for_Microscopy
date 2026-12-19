"""Seed 1 (10-30 nm rods): what do the wanted rods look like in the 8 um underfocus tiles?"""
import os, sys, math
os.environ["TAG"] = "e3"
os.environ["SEED"] = "1"
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
import l4f
from l4f import *

lam = res["electron_wavelength_pm"] * 1e-3
U = res["defocus_underfocus_tiles_nm"]
twoD = 2 * math.sqrt(lam * U)
print("2*delta", twoD, "n tiles", len(tiles))
# true rod dimensions
asp = tr[:, 3]
dq = tr[:, 2]
dd_ = dq / (1.5 * np.maximum(asp, 1.0)) ** (1.0 / 3.0)
LL = asp * dd_
rod = box & (asp >= 3)
print("rods in box", rod.sum(), "wanted", len(WANT))
print("wanted: width d percentiles", np.percentile(dd_[WANT], [10, 50, 90]).round(1), "L", np.percentile(LL[WANT], [10, 50, 90]).round(1),
      "aspect", np.percentile(asp[WANT], [10, 50, 90]).round(1))
print("all rods d_eq hist", np.histogram(dq[rod], bins=[0, 10, 20, 30, 40, 60, 100, 200])[0])

# tile 0: find components near wanted rods
ti = 0
dets, info = comps(ti, 2, 3.0, 1.0)
pose = poses[ti]
rows = []
for dd in dets:
    q = np.array([(dd["col"] - 1023.5) * px, (dd["row"] - 1023.5) * px])
    X = pose + Ginv @ q
    dist = np.hypot(tr[:, 0] - X[0], tr[:, 1] - X[1])
    dist[~box] = 1e9
    j = int(np.argmin(dist))
    if dist[j] <= 0.5 * tr[j, 2] + 8:
        rows.append((tr[j, 2], tr[j, 3], dd_[j], LL[j], dd["major"] * px, dd["minor"] * px, dd["area"] * px * px, dd["solidity"], dd["z"], int(j in WANT), dd["nn45"] if "nn45" in dd else -1))
R = np.array(rows)
print("components matched to a truth particle in tile 0:", len(R))
# wanted rods only
s = R[:, 9] == 1
print("wanted rods with a component:", s.sum(), "of wanted in tile (approx)")
print("true d_eq  asp   w     L   | meas major minor  area   sol   z")
for r in R[s][:30]:
    print("%5.1f %5.1f %5.1f %5.1f | %5.1f %5.1f %7.0f %5.2f %5.1f" % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]))
# regression of meas major vs true L, minor vs true w for wanted rods
print("meas major - true L: median %.1f ; meas minor - true w: median %.1f" % (np.median(R[s, 4] - R[s, 3]), np.median(R[s, 5] - R[s, 2])))
print("meas aspect median", np.median(R[s, 4] / R[s, 5]), "q10 q90", np.percentile(R[s, 4] / R[s, 5], [10, 90]))
