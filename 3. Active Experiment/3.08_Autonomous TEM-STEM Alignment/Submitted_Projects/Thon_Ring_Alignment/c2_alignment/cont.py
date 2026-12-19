"""Aperture-continuation fit with torch autograd and cropped models. python cont.py SEED [SEED ...]   (dev: errors vs truth)"""
import sys, time
import numpy as np, torch
import tmodel as M, fit_poc as F
from basin import TOL

P_LOW = [0, 2, 3, 4, 5, 6, 7]
P_MID = [0, 1, 2, 3, 4, 5, 6, 7]
P_ALL = list(range(10))
STAGES = [  # (aperture mrad, active params, crop N)
    (5, P_LOW, 192), (7, P_LOW, 192), (10, P_MID, 256), (14, P_MID, 256),
    (19, P_ALL, 320), (26, P_ALL, 384), (35, P_ALL, 512), (45, P_ALL, 512),
]
_CM = {}


def model_for(th, Nc):
    if (th, Nc) not in _CM:
        _CM[(th, Nc)] = M.CropModel(Nc, th)
    return _CM[(th, Nc)]


def run_stage(obs_t, x0, th, active, Nc, iters=40):
    cm = model_for(th, Nc)
    o = obs_t[cm.ys, cm.xs]
    act = torch.zeros(10, dtype=torch.float64); act[active] = 1
    x = x0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([x], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-10, tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        xe = x0 + (x - x0) * act
        l = ((cm.forward_pts(xe)[0] - o) ** 2).sum()
        l.backward()
        return l
    opt.step(closure)
    xe = (x0 + (x - x0) * act).detach()
    return xe, closure().item()


def solve(obs, starts, truth=None, verbose=True, topk=8):
    obs_t = torch.tensor(obs, dtype=torch.float64)
    th, act, Nc = STAGES[0]
    res = []
    for s in starts:
        x, l = run_stage(obs_t, s, th, act, Nc)
        res.append((l, x))
    res.sort(key=lambda r: r[0])
    if verbose:
        print("  stage-1 best losses", [round(r[0], 1) for r in res[:4]], flush=True)
    best = None
    for rank, (l1, x) in enumerate(res[:topk]):
        for th, act, Nc in STAGES[1:]:
            x, l = run_stage(obs_t, x, th, act, Nc)
        if verbose:
            print(f"   cand {rank} stage-1 loss {l1:7.1f} -> final loss {l:10.2f}", flush=True)
        if best is None or l < best[1]:
            best = (x, l)
        if l < 1.0:  # exact fit: done
            break
    return best


def grid_starts():
    out = []
    for c1 in (-25, 0, 25):
        for a1x in (-80, 0, 80):
            for a1y in (-80, 0, 80):
                v = torch.zeros(10, dtype=torch.float64); v[0], v[2], v[3] = c1, a1x, a1y
                out.append(v)
    return out


if __name__ == "__main__":
    import temview_kit as tk
    m = tk.connect()
    for seed in [int(a) for a in sys.argv[1:]] or [1]:
        m.set(kV=200); m.challenge('corrector-ronch', seed=seed)
        tv = torch.tensor(F.truth_vec(m.reveal()['hidden']['terms']) / F.SCALE)
        obs = np.asarray(m.acquire().arrays['pattern'])
        t = time.time()
        x, l = solve(obs, grid_starts(), tv)
        e = ((x - tv).abs() / TOL)
        print(f"seed {seed}: loss {l:.3f} time {time.time()-t:.0f}s max err/tol {e.max().item():.2f}  err/tol {e.numpy().round(2)}", flush=True)
        m.end_challenge()
