"""Offline: compare candidate detections with ground truth; profile _analyse."""
import sys, pickle, math, time, cProfile, pstats, importlib.util
import numpy as np

LAB = "results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"
SK = "results/factory_runs/1218-044658_find_particles_X15/loop1/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("sk0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = int(sys.argv[1])
d = pickle.load(open(LAB + "seed%d.pkl" % seed, "rb"))
lo, hi = d["params"]["size_nm"]
a_lo, a_hi = d["params"]["aspect"]
truth = d["truth"]
det = np.array([x[:4] for x in d["det"]])  # x,y,eqd,a (stage nm incl x0)
x0, y0 = d["x0y0"]
print("seed", seed, d["params"], "ntrue_all", len(truth), "ndet", len(det))
want = [t for t in truth if lo <= t[2] <= hi and a_lo <= t[3] <= a_hi]
print("wanted", len(want))
# map truth frame to skill frame: positions returned are x0*1e9+vx ; compare directly
rows = []
for (tx, ty, tD, tA, tk) in want:
    dd = np.hypot(det[:, 0] - tx, det[:, 1] - ty)
    j = int(np.argmin(dd))
    tol = 0.5 * tD + 5
    rows.append((tx, ty, tD, tA, tk, dd[j], tol, det[j, 2], det[j, 3]))
print("true: D, aspect, kind | nearest det dist, tol | det D, det aspect | accepted?")
nm = 0
for r in sorted(rows, key=lambda r: r[2]):
    tx, ty, tD, tA, tk, dist, tol, mD, mA = r
    inwin = lo <= mD <= hi and a_lo / 1.2 <= mA <= a_hi * 1.2
    flag = "HIT" if dist <= tol else "far"
    if dist <= tol and inwin:
        nm += 1
    print("  D %6.1f A %5.2f %-6s | dist %6.1f tol %5.1f | D %6.1f A %5.2f | %s %s" % (
        tD, tA, tk, dist, tol, mD, mA, flag, "IN" if inwin else "out"))
print("matched-by-window", nm, "of", len(want))
# systematic bias of measured D vs true for nearby matches (all true particles with a det within tol)
ratios = []
for (tx, ty, tD, tA, tk) in truth:
    dd = np.hypot(det[:, 0] - tx, det[:, 1] - ty)
    j = int(np.argmin(dd))
    if dd[j] <= 0.5 * tD + 5:
        ratios.append((tD, tA, tk, det[j, 2], det[j, 3]))
ratios = np.array([(r[0], r[1], r[3], r[4]) for r in ratios])
if len(ratios):
    for lo_d, hi_d in ((5, 15), (15, 25), (25, 40), (40, 70), (70, 200)):
        s = (ratios[:, 0] >= lo_d) & (ratios[:, 0] < hi_d)
        if s.sum() > 3:
            print("true D %d-%d: n=%d  measured/true D median %.2f  (p25 %.2f p75 %.2f)  aspect meas/true median %.2f" % (
                lo_d, hi_d, s.sum(), np.median(ratios[s, 2] / ratios[s, 0]),
                np.percentile(ratios[s, 2] / ratios[s, 0], 25), np.percentile(ratios[s, 2] / ratios[s, 0], 75),
                np.median(ratios[s, 3] / ratios[s, 1])))

# profile analysis
tiles = [(ij, x.astype(np.float64)) for ij, x in d["tiles"]]
tl = [dict(ij=ij, x=x) for ij, x in tiles]
pr = cProfile.Profile()
t = time.time()
pr.enable()
res = mod._analyse(tl, d["px"], tl[0]["x"].shape[0], x0, y0, d["params"]["size_nm"], d["params"]["aspect"])
pr.disable()
print("analyse %.2fs, %d positions" % (time.time() - t, len(res["positions_nm"])))
pstats.Stats(pr).sort_stats("cumulative").print_stats(14)
