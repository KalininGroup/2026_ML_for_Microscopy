import sys, math, importlib.util, pickle
import numpy as np
sys.path.insert(0, "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
import replay
spec = importlib.util.spec_from_file_location("skill_try", replay.SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(replay.LAB + "exp3_seed%d.pkl" % seed, "rb"))
fm = replay.FakeM(d["rec"], d["truth"]["centre_nm"])
out = mod.run(fm, **d["params"])
print(replay.score(d, out))
print({k: v for k, v in out.items() if k != "positions_nm"})
kept = mod._LAST
pos = np.array([o["pos"] for o in kept])
x0 = np.array(d["truth"]["centre_nm"])
pos = pos + x0
area = np.array([o["area"] * o["pix"] ** 2 for o in kept])
eqd = np.array([o["eqd"] for o in kept])
asp = np.array([o["asp"] for o in kept])
dep = np.array([o["depth"] for o in kept])
tr = d["particles"]
T = np.array([[p["x"], p["y"]] for p in tr])
E = np.array([p["eqd"] for p in tr])
print("kept", len(pos), "truth", len(T))
dist = np.hypot(pos[:, None, 0] - T[None, :, 0], pos[:, None, 1] - T[None, :, 1])
j = dist.argmin(axis=1)
dm = dist[np.arange(len(pos)), j]
ok = dm < 0.5 * E[j] + 5
print("frac matched", ok.mean(), "n matched", ok.sum())
print("nearest-truth distance pct", np.percentile(dm, [10, 25, 50, 75, 90]).round(1))
dd = (T[None, :, :] - pos[:, None, :]).reshape(-1, 2)
m = np.all(np.abs(dd) < 600, axis=1)
H, xe, ye = np.histogram2d(dd[m, 0], dd[m, 1], bins=[60, 60], range=[[-600, 600], [-600, 600]])
a, b = np.unravel_index(H.argmax(), H.shape)
print("vote peak at", (xe[a] + xe[a + 1]) / 2, (ye[b] + ye[b + 1]) / 2, "votes", H.max(), "median", np.median(H))
big = eqd > 30
print("detections eqd>30:", big.sum(), "matched", ok[big].sum())
for name, v in (("depth", dep), ("eqd", eqd)):
    print(name, "matched pct", np.percentile(v[ok], [5, 25, 50, 75, 95]).round(3) if ok.any() else None, "unmatched pct", np.percentile(v[~ok], [5, 25, 50, 75, 95]).round(3))
