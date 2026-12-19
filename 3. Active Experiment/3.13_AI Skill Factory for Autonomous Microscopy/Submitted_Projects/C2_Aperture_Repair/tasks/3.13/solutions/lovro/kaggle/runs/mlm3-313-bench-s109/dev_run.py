"""Factory runner: prepare a seeded task, run one skill, print its output and the truth check (with timing)."""
import sys, json, time, importlib.util
from tw import *
task, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(",")]
path = sys.argv[3] if len(sys.argv) > 3 else f"skills/{task}.py"
spec = importlib.util.spec_from_file_location("sk", path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
m = connect()
for seed in seeds:
    params, truth = bench.prepare(m, task, seed)
    t0 = time.time()
    try:
        out, err = mod.run(m, **params), None
    except Exception as ex:
        import traceback; traceback.print_exc(); out, err = {}, repr(ex)
    dt = time.time() - t0
    ok, det = bench.check(m, task, params, truth, out)
    short = {k: v for k, v in (out or {}).items() if k != "positions_nm"}
    print(json.dumps(dict(task=task, seed=seed, ok=bool(ok), seconds=round(dt, 1), check=det, out=short, err=err), default=float), flush=True)
