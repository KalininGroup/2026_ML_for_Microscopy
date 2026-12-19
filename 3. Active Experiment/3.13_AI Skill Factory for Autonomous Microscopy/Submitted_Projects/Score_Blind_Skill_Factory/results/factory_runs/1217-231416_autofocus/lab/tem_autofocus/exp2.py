import sys, time, importlib.util
import numpy as np
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench
from factory import guard

PATH = sys.argv[1] if len(sys.argv) > 1 else "<repo>/results/factory_runs/1217-231416_autofocus/round1/tem_autofocus/try1/skill.py"
SEEDS = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [3, 11, 25, 40, 77, 120, 201, 250, 333, 410]
print("guard:", guard.check(open(PATH).read()), flush=True)
spec = importlib.util.spec_from_file_location("skmod", PATH)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
ends, times = [], []
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in SEEDS:
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        d0 = sk.metrics(m)["defocus_nm"]
        t0 = time.time()
        res = mod.run(m, **params)
        dt = time.time() - t0
        d1 = sk.metrics(m)["defocus_nm"]
        dbg = res.get("debug", {})
        ends.append(d1); times.append(dt)
        print("seed %d start %.0f -> end %.1f nm  %.2fs n=%s method=%s err=%s" % (
            seed, d0, d1, dt, res.get("n_images"), res.get("method"), res.get("error")), flush=True)
        print("   ", {k: (np.round(v, 2).tolist() if not k.startswith("it") else v) for k, v in dbg.items()}, flush=True)
    print("max|end| %.1f mean time %.2f" % (np.max(np.abs(ends)), np.mean(times)))
