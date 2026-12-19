"""How far from the truth does gradient descent on the exact model still converge?  python basin.py SEED"""
import sys, time
import numpy as np, torch
import tmodel as M, ronch_model as R, fit_poc as F
import temview_kit as tk

TOL = torch.tensor([0.7, 1.55, 0.7, 0.7, 35, 35, 11.6, 11.6, 1.55, 1.55], dtype=torch.float64)  # nm / um giving pi/4 at 30 mrad


def refine(obs_t, x0, iters=150):
    x = x0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([x], lr=1.0, max_iter=iters, history_size=30, line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-14)

    def closure():
        opt.zero_grad()
        l = ((M.forward(x)[0] - obs_t) ** 2).sum()
        l.backward()
        return l
    opt.step(closure)
    return x.detach(), closure().item()


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    m = tk.connect(); m.set(kV=200); m.challenge('corrector-ronch', seed=seed)
    tv = torch.tensor(F.truth_vec(m.reveal()['hidden']['terms']) / F.SCALE)
    obs = np.asarray(m.acquire().arrays['pattern']); obs_t = torch.tensor(obs, dtype=torch.float64)
    rng = np.random.default_rng(0)
    for eps in (1, 3, 10, 30, 100):
        for rep in range(3):
            x0 = tv + eps * TOL * torch.tensor(rng.standard_normal(10))
            t = time.time()
            x, l = refine(obs_t, x0)
            err = ((x - tv).abs() / TOL)
            print(f"eps {eps:4d} rep {rep} final loss {l:10.2f} max err/tol {err.max().item():8.2f} {time.time()-t:5.1f}s", flush=True)
