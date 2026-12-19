"""Dev: time each step of a skill (wraps its module-level helper functions)."""
import importlib.util, sys, time, functools, collections
from tw import *
task, seed = sys.argv[1], int(sys.argv[2])
spec = importlib.util.spec_from_file_location("sk", f"skills/{task}.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
T = collections.defaultdict(lambda: [0, 0.0]); depth = [0]
for name in [n for n in dir(mod) if n.startswith("_") and not n.startswith("__") and callable(getattr(mod, n))]:
    f = getattr(mod, name)
    def wrap(f=f, name=name):
        @functools.wraps(f)
        def g(*a, **k):
            depth[0] += 1; t = time.time()
            try: return f(*a, **k)
            finally:
                depth[0] -= 1
                if depth[0] == 0: T[name][0] += 1; T[name][1] += time.time() - t
        return g
    setattr(mod, name, wrap())
m = connect(); params, truth = bench.prepare(m, task, seed)
t0 = time.time(); out = mod.run(m, **params); dt = time.time() - t0
ok, det = bench.check(m, task, params, truth, out)
print(task, seed, "ok", ok, "total %.1f s" % dt, det)
for k, (n, t) in sorted(T.items(), key=lambda kv: -kv[1][1]): print(f"   {k:16s} calls {n:3d}  {t:6.1f} s")
