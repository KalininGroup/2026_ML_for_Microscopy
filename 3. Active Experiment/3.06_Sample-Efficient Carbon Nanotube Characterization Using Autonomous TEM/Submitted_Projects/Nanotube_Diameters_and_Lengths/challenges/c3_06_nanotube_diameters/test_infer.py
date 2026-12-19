"""Inference alone, on perfect measurements of simulated objects drawn from each training sample's true recipe."""
import pathlib, sys, time, tomllib
import numpy as np
from infer import posterior
from prior import Q, reactor

T = pathlib.Path("../../ext/tem_cnt_data/train")
rng = np.random.default_rng(1)
for N in [int(a) for a in sys.argv[1:]] or [10, 30, 100]:
    res, t0 = {}, time.time()
    for f in sorted(T.glob("*.toml"), key=lambda f: int(f.stem[1:])):
        text = f.read_text(); kinds = tomllib.loads(text)["cnt"][0]["kind"]
        per = np.array([1 - k["bundle"][0] + k["bundle"][0] * max(1, k["bundle"][1]) for k in kinds])
        w = np.array([k["weight"] for k in kinds]); r = w / per; r /= r.sum()
        y, n = [], []
        for c in rng.choice(len(kinds), N, p=r):
            k = kinds[c]; b = k["bundle"]
            m = rng.geometric(1 / b[1]) if b[1] > 1 and rng.random() < b[0] else 1
            y.append(np.log(np.maximum(k["d"][0] * np.exp(k["d"][1] * rng.standard_normal(m)), .4)).mean()); n.append(m)
        est, info = posterior(np.array(y) + .03 * rng.standard_normal(N), n, np.full(N, .03), reactor(text), rng)
        c = rng.choice(len(w), 200000, p=w / w.sum()); d = np.array([k["d"] for k in kinds])
        tr = np.quantile(np.maximum(d[c, 0] * np.exp(d[c, 1] * rng.standard_normal(len(c))), .4), Q)
        res[f.stem] = np.abs(est - tr).mean()
    print(N, "objects: mean W1", round(np.mean(list(res.values())), 3), f"{time.time()-t0:.0f}s", " ".join(f"{k}:{v:.2f}" for k, v in res.items() if v > .25), flush=True)
