import sys, time, importlib.util, numpy as np
from factory.twin import twin, bench
spec = importlib.util.spec_from_file_location("sk_try1", "results/factory_runs/1217-223050_smoke/round1/tem_autofocus/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=11) as port:
    m = sk.connect(port)
    t0 = (0.0, 0.0)
    for seed in seeds:
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        D = sk.metrics(m)["defocus_nm"]
        for rep in range(4):
            t = time.time()
            sh, q, px = mod._pair(m, t0)
            print("seed %d D=%.0f rep %d: sh=%s q=%.3f  (%.2fs)" % (seed, D, rep, np.round(sh, 2), q, time.time() - t))
