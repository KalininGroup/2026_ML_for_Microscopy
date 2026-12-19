import sys, importlib.util, json
import numpy as np
from factory.twin import twin, bench
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 83
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    i0 = o.intensity
    i1, lit = mod._spread_beam(m, i0)
    p0 = mod._stage_xy_nm(m)
    imgs = {}
    for name, d, n, t in [("r0", (0, 0), 512, 0.2), ("r1x", (750, 0), 512, 0.2), ("r1y", (0, 750), 512, 0.2),
                          ("b0", (0, 0), 1024, 0.4), ("b1x", (750, 0), 1024, 0.4)]:
        mod._move_stage_nm(m, p0 + np.array(d))
        im, px = mod._acq(m, n, t)
        imgs[name] = im
        print(name, im.shape, "mean", im.mean(), "px", px, "stage readback", mod._stage_xy_nm(m) - p0)
    np.savez(LAB + "exp4_seed%d.npz" % seed, **imgs)
    mod._move_stage_nm(m, p0)
    o.intensity = i0
