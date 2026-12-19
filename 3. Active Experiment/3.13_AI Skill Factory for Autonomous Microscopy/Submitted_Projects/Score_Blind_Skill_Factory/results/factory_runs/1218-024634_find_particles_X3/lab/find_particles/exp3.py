import sys, json, importlib.util
import numpy as np
from factory.twin import twin, bench

SK = "results/factory_runs/1218-024634_find_particles_X3/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("t1", SK)
t1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t1)
sk = bench()
# which seeds are compact queries? replicate prepare's rng offline
cands = []
for s in range(1, 40):
    rng = np.random.default_rng(s)
    rng.uniform(-2e-6, 2e-6); rng.uniform(-2e-6, 2e-6)
    lo = float(rng.choice([10, 20, 40])); comp = rng.uniform() < 0.5
    cands.append((s, lo, comp))
comp_seeds = [c for c in cands if c[2] and c[1] >= 20][:2]
print("compact candidates", comp_seeds)
seeds = [int(a) for a in sys.argv[1:]] or [comp_seeds[0][0], 26]
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        mt0 = sk.metrics(m); i0 = float(m.optics.intensity); mg0 = m.optics.magnification.value
        res = t1.run(m, **params)
        mt1 = sk.metrics(m); i1 = float(m.optics.intensity); mg1 = m.optics.magnification.value
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, ok, det, "P", res.get("blur_P_nm"), "n_img", res.get("n_images"), "sec %.1f" % res.get("seconds", -1),
              "notes", res.get("notes"), "ndet", res.get("n_detected"))
        print("   defocus %.3f -> %.3f nm; intensity %.4f -> %.4f; mag %s -> %s" % (mt0["defocus_nm"], mt1["defocus_nm"], i0, i1, mg0, mg1))
