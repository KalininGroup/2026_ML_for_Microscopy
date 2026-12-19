"""exp 3: run try1 skill on a few seeds, print F1, restoration, time."""
import importlib.util, sys
from factory.twin import twin, bench

SK = "results/factory_runs/1218-024554_find_particles_X1/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("s1", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        o = m.optics
        b = (o.intensity, o.focusing.tem.defocus, o.magnification.value)
        res = mod.run(m, **params)
        a = (o.intensity, o.focusing.tem.defocus, o.magnification.value)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, ok, det, "%.1f s" % res["seconds"])
        print("  before", b, "after", a)
        print("  ", {k: v for k, v in res.items() if k not in ("positions_nm",)})
