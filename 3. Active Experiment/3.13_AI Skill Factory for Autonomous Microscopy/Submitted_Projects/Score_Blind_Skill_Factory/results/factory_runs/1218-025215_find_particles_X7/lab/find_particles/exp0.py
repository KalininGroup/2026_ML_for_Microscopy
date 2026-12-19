"""Experiment 0: what does ground truth say about one frame (mtruth keys, particle record fields)."""
import json, sys, importlib.util
import numpy as np
from factory.twin import twin, bench

sk = bench()
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop4/find_particles/try0/skill.py"
spec = importlib.util.spec_from_file_location("skm", SKILL)
skm = importlib.util.module_from_spec(spec); spec.loader.exec_module(skm)

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 490
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    img, px = skm._acq(m, 256, 0.1)
    mt = json.loads(sk._cfg(m).get_value("twin.mtruth"))
    print(json.dumps(mt)[:1500])
    print(sk.metrics(m))
    cx, cy = truth["centre_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 500, cy - 500, cx + 500, cy + 500)
    print(len(ps)); print(ps[:3])
    print(m.optics.magnification.value, m.optics.intensity, m.optics.spot_size_index)
    f = m.optics.focusing.tem
    print("defocus", f.defocus)
