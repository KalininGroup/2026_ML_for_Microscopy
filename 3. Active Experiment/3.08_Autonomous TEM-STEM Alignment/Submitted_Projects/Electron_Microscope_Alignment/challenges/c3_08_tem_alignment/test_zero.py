import sys, time, torch
from solver import Solver, RADII
from ronch_sim import RANGE
from scenarios_score import phase_error
S = Solver(); dev = "cuda"
def trial(k, span, n=6, dose=300, **kw):
    knobs = torch.zeros(k, 10, device=dev); knobs[:, 0] = torch.linspace(-span, span, k); torch.manual_seed(5); out = []; t = time.time()
    for _ in range(n):
        p = (torch.rand(1, 10, device=dev) * 2 - 1) * RANGE.to(dev); film = S.sim.film(1)
        x = S.sim(p + knobs, film.expand(k, -1, -1)); x = torch.poisson(x * dose) / dose
        q, l, _ = S.fit(x, knobs, **kw); out.append((phase_error(q - p), l.item()))
    print(f"{k} img +-{span} {kw}: solved {sum(e < 1 for e, _ in out)}/{n}", " ".join(f"{e:.2f}({l:.0e})" for e, l in out), f"{(time.time()-t)/n:.0f}s", flush=True)
if __name__ == "__main__":
    for lr in (.05, .15):
        for ridge in (3e-4, 3e-3): trial(16, 300, lr=lr, ridge=ridge)
    trial(16, 150, lr=.05); trial(16, 600, lr=.05); trial(24, 400, lr=.05); trial(16, 300, lr=.05, film_lr=.1)
