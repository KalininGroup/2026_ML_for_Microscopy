"""Is the hand-written gradient of fast_sim.py the same as the automatic one? And how long does each take? python check_fast.py (no GPU)"""
import time

import torch

from drift_solver import Shifted
from fast_sim import FastGrad, cores
from ronch_sim import RANGE

torch.manual_seed(0); sim = Shifted("cpu"); k = 16
film = sim.film(1)[0].requires_grad_(True); p = ((torch.rand(k, 10) - .5) * RANGE * .6).requires_grad_(True); s = torch.randn(k, 2).requires_grad_(True)
amp = sim(p + .05 * RANGE, film[None] * .8, s).detach().sqrt()
m = torch.sigmoid((.02 - (torch.linspace(-1, 1, 256)[None] ** 2 + torch.linspace(-1, 1, 256)[:, None] ** 2).sqrt() * .0486) / .0006) * sim.mask


def auto():
    loss = ((sim(p, film[None], s).clamp(min=1e-6).sqrt() - amp) ** 2 * m).sum() / m.sum() / k
    return (loss.detach(), *torch.autograd.grad(loss, (p, s, film)))


def clock(f, n=4):
    f(); t = time.time(); [f() for _ in range(n)]
    return (time.time() - t) / n


a = auto()
for n in [n for n in (1, 2, 4, 8, 12) if n <= cores()]:
    F = FastGrad(sim, n); f = lambda: F(p.detach(), s.detach(), film.detach(), amp, m)
    print("threads", n, "relative differences", ["%.0e" % float((x - y).norm() / x.norm()) for x, y in zip(a, f())], "seconds %.3f" % clock(f))
print("automatic, seconds %.3f" % clock(auto), "threads", torch.get_num_threads())
