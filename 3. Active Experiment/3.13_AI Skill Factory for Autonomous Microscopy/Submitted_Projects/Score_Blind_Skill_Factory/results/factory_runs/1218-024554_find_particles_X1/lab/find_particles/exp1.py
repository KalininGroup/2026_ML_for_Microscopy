"""Experiment 1: run the best skill (loop5 try0) with debug=True on one compact 40-120 nm seed and store, for every
candidate it kept, the measured size next to the true particle that sits under it (development only)."""
import importlib.util
import json
import math
import pickle
import sys

import numpy as np

sys.path.insert(0, ".")
from factory.twin import twin, bench

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 344
OUT = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
SK = "results/factory_runs/1218-024554_find_particles_X1/loop5/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skill_try0", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", SEED)
    print(params)
    res = mod.run(m, debug=True, **params)
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    print(len(ps), ps[0])
    chk = sk.check(m, "find_particles", params, truth, res)
    print(chk)
    tr = []
    for p in ps:
        tr.append(dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, D=p["equivalent_diameter_nm"], asp=sk._aspect(p),
                       raw={k: (v if not isinstance(v, (np.ndarray,)) else v.tolist()) for k, v in p.items()}))
    det = res["detections"]
    pickle.dump(dict(truth=tr, det=det, res={k: v for k, v in res.items() if k not in ("tiles",)}, params=params,
                     check=chk), open(OUT + "exp1_seed%d.pkl" % SEED, "wb"))
    print("saved")
