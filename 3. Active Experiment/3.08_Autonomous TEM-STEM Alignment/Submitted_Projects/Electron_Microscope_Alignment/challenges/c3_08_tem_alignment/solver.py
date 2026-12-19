"""Blind Ronchigram solver: finds the specimen film and the 10 aberrations that explain images taken at known knob changes.

Coarse to fine in angle: inside a small cone even large aberrations are small phases, so the fit starts there and opens the
cone step by step. A weak prior (the declared range of the hidden values) holds the terms a small cone cannot see yet.
The residual tells whether the solution is right, without knowing the answer.
"""
import torch
from ronch_sim import RANGE, UNIT, W, AP, Ronchigram

ORDER = torch.tensor([2, 4, 2, 2, 3, 3, 3, 3, 4, 4.])
RADII = (.004, .006, .008, .011, .015, .020, .027, .035, .045)


class Solver:
    def __init__(self, device="cuda"):
        self.sim, self.dev = Ronchigram(device), device
        u = ((torch.arange(W, device=device) + .5) / W * 2 - 1) * AP * 1.08
        self.R = torch.hypot(*torch.meshgrid(u, u, indexing="ij"))
        self.unit, self.prior, self.order = UNIT.to(device), (UNIT * RANGE).to(device), ORDER.to(device)

    def fit(self, imgs, knobs, p0=None, prior=1., radii=RADII, steps=100, lr=.15, film_lr=.03, ridge=3e-4, film0=None, b=1):
        """imgs k x W x W, knobs k x 10 -> p (b x 10), residual (b). b = number of starts p0 (b x 10) fitted together."""
        k = len(knobs); z0 = torch.zeros(b, 10, device=self.dev) if p0 is None else p0 * self.unit
        z = z0.clone(); film = torch.zeros(b, 512, 512, device=self.dev) if film0 is None else film0.clone()
        width = self.prior * prior; amp = imgs.clamp(min=0).sqrt()[None]
        for r in radii:
            s = torch.minimum((.030 / r) ** self.order, width)          # step size: what this cone can see, or the prior
            y = (z / s).clone().requires_grad_(True); film = film.detach().requires_grad_(True)
            opt = torch.optim.Adam([{"params": [y], "lr": lr}, {"params": [film], "lr": film_lr}], betas=(.9, .99))
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps); m = torch.sigmoid((r - self.R) / .0006) * self.sim.mask
            for _ in range(steps):
                p = (y * s / self.unit)[:, None] + knobs[None]
                pred = self.sim(p.reshape(-1, 10), film[:, None].expand(-1, k, -1, -1).reshape(-1, 512, 512)).view(b, k, W, W)
                res = ((pred.clamp(min=1e-6).sqrt() - amp) ** 2 * m).sum((1, 2, 3)) / m.sum() / k
                loss = res + ridge * (((y * s - z0) / width) ** 2).mean(1) + 1e-4 * (film ** 2).mean((1, 2))
                opt.zero_grad(); loss.sum().backward(); opt.step(); sch.step()
            z = (y * s).detach()
        return z / self.unit, res.detach(), film.detach()
