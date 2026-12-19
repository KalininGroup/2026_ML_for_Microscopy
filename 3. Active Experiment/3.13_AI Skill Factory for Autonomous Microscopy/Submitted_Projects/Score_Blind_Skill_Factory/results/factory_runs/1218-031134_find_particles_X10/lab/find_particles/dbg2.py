import sys, math, importlib.util, pickle
import numpy as np
sys.path.insert(0, "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
import replay
spec = importlib.util.spec_from_file_location("skill_try", replay.SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(replay.LAB + "exp3_seed%d.pkl" % seed, "rb"))
orig = mod._reg


def wrapped(ref, mov, pred):
    r = orig(ref, mov, pred)
    print("  _reg shapes", ref.shape, mov.shape, "pred", np.round(pred, 1), "->", np.round(r[0], 1), "score", round(r[1], 3))
    return r


mod._reg = wrapped
fm = replay.FakeM(d["rec"], d["truth"]["centre_nm"])
out = mod.run(fm, **d["params"])
x0 = np.array(d["truth"]["centre_nm"])
print("x0", x0)
for r in d["rec"]:
    if r["n"] == 1024:
        print("tile stage rel", np.round(np.array(r["stage"]) - x0, 1))
