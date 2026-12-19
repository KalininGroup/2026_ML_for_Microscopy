"""python evaluate.py FOLDER OUT [budget]: runs the agent on every sample; score.py's distance at each checkpoint."""
import pathlib, sys, time
import numpy as np
import temtwin
from agent import Eyes, run
from prior import reactor
from scope_modes import N

KIT = pathlib.Path("../../ext/tem_cnt_data")
folder, out = sys.argv[1], sys.argv[2]
budget = float(sys.argv[3]) if len(sys.argv) > 3 else 300.
names = sys.argv[4].split(",") if len(sys.argv) > 4 else None
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
argv, sys.argv = sys.argv, ["score.py", "/dev/null", "/nonexistent"]
ns = {}  # the official truth(), without running the official main lines
exec((KIT / "score.py").read_text().split("\nw = {")[0].replace("np.load(sys.argv[1])", "{}"), ns)
eyes, rows, est = Eyes(), {}, {}
for f in sorted((KIT / folder).glob("*.toml"), key=lambda f: int(f.stem[1:])):
    if names and f.stem not in names:
        continue
    text, w0 = f.read_text(), time.time()
    scope, _ = temtwin.open(f"{folder}-{f.stem}", samples=[text], seed=seed, n=N)
    keep = []
    res, meas, info = run(scope, reactor(text), eyes, budget, keep=keep)
    # t, x um, y um, survey (ln d, error, n, area), zoom (ln d, error, n, area)
    np.save(f"{out}_meas.npy", np.array([[k["t"], *np.array(k["pos"]) * 1e6, *k["survey"][2:], *k["zoom"][2:]] for k in keep]))
    tr = ns["truth"](f)
    rows[f.stem] = {t: float(np.abs(np.quantile(e, ns["q"]) - tr).mean()) for t, e in res.items()}
    for t, e in res.items():
        est.setdefault(t, {})[f.stem] = e
    print(f.stem, "objects", len(meas), " ".join(f"{t}s {v:.3f}" for t, v in rows[f.stem].items()), {k: round(v, 2) for k, v in info.items()}, f"wall {time.time()-w0:.0f}s", flush=True)
print("MEAN", " ".join(f"{t}s {np.mean([r[t] for r in rows.values()]):.3f}" for t in next(iter(rows.values()))))
for t, e in est.items():
    np.savez(f"{out}_{t}s.npz", **e)
