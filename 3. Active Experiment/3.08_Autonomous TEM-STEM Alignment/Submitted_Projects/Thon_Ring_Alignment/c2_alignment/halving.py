"""Successive-halving continuation solver. python halving.py N0 SEED...   (dev: prints success vs truth)"""
import sys, time
import numpy as np, torch
import cont as C, fit_poc as F, tmodel as M
from basin import TOL
import temview_kit as tk

PLAN = [  # (aperture, params, crop, iters, keep_after)
    (5, C.P_LOW, 192, 25, 24), (7, C.P_LOW, 192, 30, 8), (10, C.P_MID, 256, 30, 4), (14, C.P_MID, 256, 30, 2),
    (19, C.P_ALL, 320, 40, 1), (26, C.P_ALL, 384, 40, 1), (35, C.P_ALL, 512, 40, 1), (45, C.P_ALL, 512, 40, 1),
]


def random_starts(n, rng):
    X = torch.zeros(n, 10, dtype=torch.float64)
    X[:, 0] = torch.tensor(rng.uniform(-35, 35, n))
    X[:, 2:4] = torch.tensor(rng.uniform(-120, 120, (n, 2)))
    X[:, 4:6] = torch.tensor(rng.uniform(-2500, 2500, (n, 2)))
    X[:, 6:8] = torch.tensor(rng.uniform(-2100, 2100, (n, 2)))
    return X


def solve(obs, n0=96, seed=0, verbose=True, tv=None, deadline=None):
    rng = np.random.default_rng(seed)
    obs_t = torch.tensor(obs, dtype=torch.float64)
    cands = [torch.zeros(10, dtype=torch.float64)] + list(random_starts(n0 - 1, rng))
    for th, act, Nc, iters, keep in PLAN:
        t = time.time(); out = []
        for x in cands:
            xe, l = C.run_stage(obs_t, x, th, act, Nc, iters=iters)
            out.append((l, xe))
        out.sort(key=lambda r: r[0])
        if verbose:
            e = ''
            if tv is not None:
                err = [((x - tv).abs() / TOL).max().item() for _, x in out[:keep]]
                e = f" best-of-kept max err/tol {min(err):.1f}; rank-of-truth-basin {[i for i, (_, x) in enumerate(out) if ((x - tv).abs() / TOL).max() < 6][:3]}"
            print(f"  {th:3d} mrad n={len(cands):3d} {time.time()-t:5.1f}s loss best {out[0][0]:9.2f} median {out[len(out)//2][0]:9.2f}{e}", flush=True)
        cands = [x for _, x in out[:keep]]
        final = out[0]
    return final[1], final[0]


if __name__ == "__main__":
    n0 = int(sys.argv[1]); m = tk.connect()
    for seed in [int(a) for a in sys.argv[2:]]:
        m.set(kV=200); m.challenge('corrector-ronch', seed=seed)
        tv = torch.tensor(F.truth_vec(m.reveal()['hidden']['terms']) / F.SCALE)
        obs = np.asarray(m.acquire().arrays['pattern'])
        t = time.time(); x, l = solve(obs, n0, tv=tv)
        e = ((x - tv).abs() / TOL)
        print(f"seed {seed}: final loss {l:.3f} time {time.time()-t:.0f}s max err/tol {e.max().item():.2f}", flush=True)
        m.end_challenge()
