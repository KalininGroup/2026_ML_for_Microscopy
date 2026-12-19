"""Which starting parameters must be right for the continuation to succeed? start = truth with a subset zeroed/perturbed.  python which_matters.py SEED"""
import sys
import numpy as np, torch
import cont as C, fit_poc as F
from basin import TOL
import temview_kit as tk

seed = int(sys.argv[1]); m = tk.connect(); m.set(kV=200); m.challenge('corrector-ronch', seed=seed)
tv = torch.tensor(F.truth_vec(m.reveal()['hidden']['terms']) / F.SCALE)
obs_t = torch.tensor(np.asarray(m.acquire().arrays['pattern']), dtype=torch.float64)
print("truth", tv.numpy().round(0))
groups = {"C1": [0], "A1": [2, 3], "A2": [4, 5], "B2": [6, 7]}
import itertools
rng = np.random.default_rng(1)


def pipeline(x):
    for th, act, Nc in C.STAGES:
        x, l = C.run_stage(obs_t, x, th, act, Nc)
    return x, l


for zero in [(), ("A2",), ("B2",), ("A2", "B2"), ("C1", "A1"), ("C1", "A1", "A2"), ("C1", "A1", "B2"), ("C1", "A1", "A2", "B2")]:
    x0 = tv.clone(); x0[[1, 8, 9]] = 0
    for g in zero:
        x0[groups[g]] = 0
    x, l = pipeline(x0)
    print(f"zeroed {str(zero):28s} -> final loss {l:10.2f} max err/tol {((x - tv).abs() / TOL).max().item():7.2f}", flush=True)
