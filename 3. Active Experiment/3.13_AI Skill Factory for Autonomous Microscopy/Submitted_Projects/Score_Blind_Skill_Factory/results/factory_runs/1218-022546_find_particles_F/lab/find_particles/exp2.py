import sys, importlib.util
sys.path.insert(0, '<repo>')
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s", '<repo>/results/factory_runs/1218-022546_find_particles_F/loop2/find_particles/try2/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
for seed in [int(a) for a in sys.argv[1:]]:
    with twin(slot=37) as port:
        m = sk.connect(port)
        params, truth = sk.prepare(m, "find_particles", seed)
        d0 = sk.metrics(m)["defocus_nm"]
        res = mod.run(m, **params)
        d1 = sk.metrics(m)["defocus_nm"]
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, "start true df", d0, "focus rb", res["focus_readback_um"], "->", d1,
              {k: res[k] for k in ("n_detected", "links", "seconds")}, ok, det)
