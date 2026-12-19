"""t1: run the try1 skill on one seed, grade it, and print the instrument state before / after."""
import sys, importlib.util, time
from factory.twin import twin, bench

spec = importlib.util.spec_from_file_location(
    "sk1", "<repo>/results/factory_runs/1218-024655_find_particles_X4/loop5/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2
sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    b = sk.metrics(m)
    t0 = time.time()
    res = S.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, res)
    a = sk.metrics(m)
    print("params", params, "ok", ok, det, "seconds %.1f" % dt)
    print({k: v for k, v in res.items() if k not in ("positions_nm",)})
    print("defocus before/after", b["defocus_nm"], a["defocus_nm"])
    print("intensity now", float(m.optics.intensity))
