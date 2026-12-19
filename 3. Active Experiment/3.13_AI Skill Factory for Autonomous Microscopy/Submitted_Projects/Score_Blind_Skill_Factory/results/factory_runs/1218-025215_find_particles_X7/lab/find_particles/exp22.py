import sys, importlib.util, json, time
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_t1", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 175
magn = float(sys.argv[2]) if len(sys.argv) > 2 else 11000
T = float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 4

with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    o = m.optics
    i0 = float(o.intensity)
    mags = list(o.magnification.available_values)
    o.magnification.value = min(mags, key=lambda v: abs(v.nominal - magn))
    i1, lit, cnt = mod._spread_beam(m, i0)
    print("intensity", i1, lit, cnt)
    img0, px = mod._acq_sum(m, 1024, T, reps)
    np.save(LAB + "exp22_full_s%d.npy" % seed, img0.astype(np.float32))
    last = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
    json.dump(last, open(LAB + "exp22_last_s%d.json" % seed, "w"), default=float)
    print("px", px, "mean", img0.mean() / reps)
    o.intensity = i0
