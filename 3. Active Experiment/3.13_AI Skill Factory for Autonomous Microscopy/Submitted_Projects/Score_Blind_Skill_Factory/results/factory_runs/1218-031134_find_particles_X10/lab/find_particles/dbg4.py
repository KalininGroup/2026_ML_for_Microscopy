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
kept = mod._LAST
x0 = np.array(d["truth"]["centre_nm"])
tr = d["particles"]
T = np.array([[p["x"], p["y"]] for p in tr])
E = np.array([p["eqd"] for p in tr])
tiles = sorted(set(o["tile"] for o in kept))
for tl in tiles:
    ks = [o for o in kept if o["tile"] == tl and o["area"] * o["pix"] ** 2 > 800 and o["edge"] > 10]
    if not ks:
        continue
    pos = np.array([o["pos"] for o in ks]) + x0
    dd = (T[None, :, :] - pos[:, None, :]).reshape(-1, 2)
    m = np.all(np.abs(dd) < 250, axis=1)
    H, xe, ye = np.histogram2d(dd[m, 0], dd[m, 1], bins=[50, 50], range=[[-250, 250], [-250, 250]])
    a, b = np.unravel_index(H.argmax(), H.shape)
    print("tile", np.round(tl, 0), "n big dets", len(ks), "peak at", (xe[a] + xe[a + 1]) / 2, (ye[b] + ye[b + 1]) / 2, "votes", H.max(), "median", np.median(H))
