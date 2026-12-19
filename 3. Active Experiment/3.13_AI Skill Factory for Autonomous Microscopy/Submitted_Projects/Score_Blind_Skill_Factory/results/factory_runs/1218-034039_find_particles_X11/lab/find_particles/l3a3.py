import json, sys, math
import numpy as np
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench
LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 204
J = json.load(open(LAB + "l3e2_seed%d.json" % seed))
pos = np.array(J["res"]["positions_nm"])
sk = bench()
import mlm3.skills as MS
with twin(slot=31) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = MS._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
P = np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"], MS._aspect(p)] for p in ps])
want = (P[:, 2] >= params["size_nm"][0]) & (P[:, 2] <= params["size_nm"][1]) & (P[:, 3] >= params["aspect"][0]) & (P[:, 3] <= params["aspect"][1])
print("truth all", len(P), "wanted", want.sum())
F = pos + np.array([ox, oy])
# nearest true particle of any kind for each returned
cls = {"wanted": 0, "other_real": 0, "none": 0}
other = []
dists = []
for f in F:
    d = np.hypot(P[:, 0] - f[0], P[:, 1] - f[1])
    tol = 0.5 * P[:, 2] + 5
    ok = np.where(d <= tol)[0]
    if len(ok) == 0:
        cls["none"] += 1
        continue
    if any(want[i] for i in ok):
        cls["wanted"] += 1
        j = [i for i in ok if want[i]][0]
        dists.append(d[j])
    else:
        cls["other_real"] += 1
        j = ok[np.argmin(d[ok])]
        other.append((P[j, 2], P[j, 3]))
print("returned", len(F), cls)
other = np.array(other)
if len(other):
    print("other real: d pct", np.percentile(other[:, 0], [5, 25, 50, 75, 95]).round(1), "aspect pct", np.percentile(other[:, 1], [5, 50, 95]).round(2))
    print("  frac d<10", (other[:, 0] < 10).mean(), " d>30", (other[:, 0] > 30).mean(), "asp>1.6", (other[:, 1] > 1.6).mean())
print("matched pos error median", np.median(dists), "p90", np.percentile(dists, 90))
# missed wanted: size distribution
hit = np.zeros(len(P), bool)
for f in F:
    d = np.hypot(P[:, 0] - f[0], P[:, 1] - f[1])
    hit |= (d <= 0.5 * P[:, 2] + 5)
for lo_, hi_ in ((10, 14), (14, 18), (18, 24), (24, 30)):
    s = want & (P[:, 2] >= lo_) & (P[:, 2] < hi_)
    print("wanted d in [%d,%d): n %d, found %.2f" % (lo_, hi_, s.sum(), hit[s].mean() if s.any() else float('nan')))
# all particle sizes
print("truth d hist (all particles):", np.histogram(P[:, 2], bins=[0, 6, 8, 10, 14, 20, 30, 40, 60, 200])[0])
# per-position match tolerance for wanted using a 3x tolerance to test for frame error
for scale in (1.0, 2.0, 4.0):
    h = np.zeros(len(P), bool)
    for f in F:
        d = np.hypot(P[:, 0] - f[0], P[:, 1] - f[1])
        h |= want & (d <= scale * (0.5 * P[:, 2] + 5))
    print("wanted hit with tol x%.0f: %.2f" % (scale, h[want].mean()))
