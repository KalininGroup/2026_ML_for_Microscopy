"""k1: offline. For seed 344/390 (40-120 nm compact), match each detection (positions in nm, frame of skill) to the nearest
true particle (any size) and tabulate measured eqd vs true eqd, material, shape. Uses saved pickles (no twin)."""
import pickle
import sys
import math
import numpy as np

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
seed = int(sys.argv[1])
r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
ox, oy = r["truth"]["offset_nm"]
det = np.array(r["out"]["detections"])      # x, y, eqd, asp, de, eq_lo, eq_hi, a_lo, a_hi  (stage nm, skill frame)
P = r["particles"]
print("n det", len(det), "n true all", len(P))
tx = np.array([p["x_nm"] - ox for p in P]); ty = np.array([p["y_nm"] - oy for p in P])
td = np.array([float(p["equivalent_diameter_nm"]) for p in P])
mat = np.array([p["material"] for p in P]); shp = np.array([p["shape"] for p in P])
print({(a, b): int(((mat == a) & (shp == b)).sum()) for a in set(mat) for b in set(shp) if ((mat == a) & (shp == b)).sum()})
cx, cy = r["truth"]["centre_nm"]
inbox = (abs(tx - cx) <= 3000) & (abs(ty - cy) <= 3000)
lo, hi = r["params"]["size_nm"]
want = inbox & (td >= lo) & (td <= hi)
print("wanted", want.sum(), "in box", inbox.sum())
for q in (want,):
    for a in set(mat):
        print(a, "wanted", int((q & (mat == a)).sum()))
# for each wanted particle: nearest detection
dx = det[:, 0][None, :] - tx[:, None]; dy = det[:, 1][None, :] - ty[:, None]
dist = np.hypot(dx, dy)
j = dist.argmin(1); dm = dist.min(1)
tol = 0.5 * td + 5
hit = dm <= tol
print("wanted with a detection within tol:", int((hit & want).sum()), "of", int(want.sum()))
# among wanted+hit: distribution of measured eqd - true
m = want & hit
meas = det[j[m], 2]
print("measured-true (nm) for wanted+hit: mean %.1f med %.1f sd %.1f" % ((meas - td[m]).mean(), np.median(meas - td[m]), (meas - td[m]).std()))
for a in set(mat):
    mm = m & (mat == a)
    if mm.sum():
        d_ = det[j[mm], 2] - td[mm]
        print("  ", a, mm.sum(), "mean %.1f sd %.1f" % (d_.mean(), d_.std()))
# wanted without detection by material
for a in set(mat):
    mm = want & ~hit & (mat == a)
    print("missed wanted", a, int(mm.sum()), "median true D %.0f" % (np.median(td[mm]) if mm.sum() else 0))
# for hits regardless of window: what is measured vs true
allhit = inbox & hit
for a in set(mat):
    for s in set(shp):
        mm = allhit & (mat == a) & (shp == s)
        if mm.sum() > 5:
            d_ = det[j[mm], 2] - td[mm]
            print("  all-hit", a, s, int(mm.sum()), "meas-true mean %.1f sd %.1f ; true D median %.0f" % (d_.mean(), d_.std(), np.median(td[mm])))
# detections that fall in the window: what are they
inwin = (det[:, 6] >= lo) & (det[:, 5] <= hi)
print("detections kept", inwin.sum())
jd = dist.argmin(0); dd = dist.min(0)
for k in np.nonzero(inwin)[0][:0]:
    pass
fp = []
for k in np.nonzero(inwin)[0]:
    # nearest true particle (any), is it within tol of itself?
    i = jd[k]
    ok = dd[k] <= 0.5 * td[i] + 5
    fp.append((ok, td[i] if ok else None, det[k, 2], mat[i] if ok else None))
ok_n = sum(1 for f in fp if f[0])
print("kept & matched to any particle", ok_n, "of", len(fp))
# kept & matched to wrong-size particle
wrong = [f for f in fp if f[0] and not (lo <= f[1] <= hi)]
print("kept, matched to particle outside window:", len(wrong), " true D of those: ", np.percentile([f[1] for f in wrong], [10, 50, 90]) if wrong else None)
unm = [f for f in fp if not f[0]]
print("kept, no true particle nearby (noise / junk):", len(unm), " meas D pct", np.percentile([f[2] for f in unm], [10, 50, 90]) if unm else None)
