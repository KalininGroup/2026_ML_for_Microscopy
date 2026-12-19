"""usage: eval_try.py <skill.py> <seed> [<seed> ...]   (seeds may be a-b ranges). Runs on twin slot 11."""
import sys, time, importlib.util, numpy as np
from factory.twin import twin, bench

path = sys.argv[1]
seeds = []
for s in sys.argv[2:]:
    if "-" in s:
        a, b = s.split("-"); seeds += list(range(int(a), int(b) + 1))
    else:
        seeds.append(int(s))
assert all(s < 500 for s in seeds), "dev seeds only"
spec = importlib.util.spec_from_file_location("skill_under_test", path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
errs, times, n_ok = [], [], 0
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        before = sk.metrics(m)["defocus_nm"]
        t0 = time.time()
        try:
            out, err = mod.run(m, **params), None
        except Exception as ex:
            out, err = None, repr(ex)
        dt = time.time() - t0
        ok, det = sk.check(m, "tem_autofocus", params, truth, out)
        n_ok += ok; errs.append(det["defocus_nm"]); times.append(dt)
        extra = {k: v for k, v in (out or {}).items() if k not in ("defocus_m",)}
        print("seed %3d before %8.1f after %8.2f nm  ok=%s  %.2fs  %s%s" % (seed, before, det["defocus_nm"], ok, dt, extra, ("  EXC " + err) if err else ""), flush=True)
errs = np.abs(errs)
print("SUMMARY ok %d/%d  mean time %.2fs  |err| mean %.2f max %.2f nm  score %.4f" % (n_ok, len(seeds), np.mean(times), errs.mean(), errs.max(), (n_ok / len(seeds)) / (1 + np.mean(times) / 300)))
