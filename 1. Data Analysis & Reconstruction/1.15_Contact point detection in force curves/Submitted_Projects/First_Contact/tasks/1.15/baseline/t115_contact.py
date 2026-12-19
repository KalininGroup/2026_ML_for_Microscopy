"""First sustained repulsive force on approach, indexed from zero."""
import numpy as np
from nsdata import load

def detect(f):
    n = f.shape[1] // 4
    base = f[:, :n]
    above = f > (base.mean(1) + 4*base.std(1))[:, None]
    run = above[:, :-2] & above[:, 1:-1] & above[:, 2:]
    idx = np.arange(run.shape[1])
    run &= (idx >= n) & (idx+2 <= f.argmax(1)[:, None])
    return np.where(run.any(1), run.argmax(1), np.nan)

maps = []
for name in ("Forward", "Backward"):
    d = load(name)
    cp = detect(d["force_nN"]).reshape(d["ny"], d["nx"])
    maps.append(cp)
    print(name, "detected", np.isfinite(cp).sum(), "/", cp.size, "median index", np.nanmedian(cp))
a,b = maps
print("total", a.size+b.size, "threshold 4 baseline SD for 3 samples")
rng = np.random.default_rng(42)
for label, other in [("paired",b), ("shuffled",rng.permutation(b.ravel()).reshape(b.shape))]:
    err = np.abs(a-other)
    err = err[np.isfinite(err)]
    print(f"{label} n={len(err)} mean_abs={err.mean():.4f} median={np.median(err):.2f} p95={np.percentile(err,95):.2f} samples within_2={np.mean(err<=2):.4%}")
