"""The blind Ronchigram solver (solver.py) for a specimen that moves: one drift velocity and a small extra jump per image are fitted with the film and the
aberrations. Without it, 0.3 A of drift from one image to the next is enough to make the fit fail (robust.py)."""
import math
import time
import numpy as np
import torch
from fast_sim import FastGrad
from ronch_sim import DX, N, W, Ronchigram
from solver import Solver


class Shifted(Ronchigram):
    """The same Ronchigram with the film moved by s (Angstrom, x and y)."""
    def __init__(self, dev):
        super().__init__(dev); f = torch.fft.fftfreq(N, d=DX, device=dev); ky, kx = torch.meshgrid(f, f, indexing="ij")
        self.L = 2 * math.pi * torch.stack([kx, ky]).flatten(1) * (self.A.flatten() > 0)

    def __call__(self, p, film, s=None):
        if s is None: return super().__call__(p, film)
        chi = (p @ self.B + s @ self.L).view(-1, N, N); psi = torch.fft.ifft2(torch.polar(self.A.expand_as(chi), -chi))
        z = torch.fft.fft2(psi * torch.polar(torch.ones_like(film), film)); q = (z.real ** 2 + z.imag ** 2).flatten(1)
        v = [q[:, i].view(-1, W, W) for i in self.idx]
        return ((v[0] * (1 - self.ax) + v[1] * self.ax) * (1 - self.ay) + (v[2] * (1 - self.ax) + v[3] * self.ax) * self.ay) * self.mask


class DriftSolver(Solver):
    def __init__(self, dev, star=False):
        """star: fit two more numbers, the axial star aberration (x and y of C3,2 in um, phase 1/4 C r^4 cos 2 angle), which TEM-view does not have."""
        super().__init__(dev); self.sim = Shifted(dev)
        if star:      # it varies as A1 with the angle's direction and as C3 with its size
            c3, ph = self.sim.B[1], 2 * torch.atan2(*(self.sim.L[j].view(N, N) for j in (1, 0))).flatten()
            self.sim.B = torch.cat([self.sim.B, torch.stack([c3 * ph.cos(), c3 * ph.sin()])])
            self.unit, self.prior, self.order = (torch.cat([v, v.new_tensor([w, w])]) for v, w in ((self.unit, float(self.unit[1])), (self.prior, 10. * float(self.unit[1])), (self.order, 4.)))
        self.fast = FastGrad(self.sim) if dev == "cpu" else None      # the same numbers about three times faster (check_fast.py)
        self.pace = None                                             # seconds for one step, one start and one image, measured during the last fit

    def fit(self, imgs, knobs, p0, prior=1., radii=(), steps=100, lr=.15, film_lr=.03, ridge=3e-4, film0=None, b=1, v0=None, spread=None, nodes=5, until=None, report=None):
        """As Solver.fit; the images must be in the order they were taken. self.last = (velocity, jumps) of each start, to pass on as v0.
        spread: a first guess (nm) of the spread of focus (the beam's energies are not all equal). It is then fitted too, as an average over a few
        focus values: that many times slower. self.spread = the fitted value.
        until: the time (time.time()) at which the fit must be over. The steps are then cut to what this computer can do, equally in all cones.
        report: called after every cone with its radius and the best aberrations so far."""
        k = len(knobs); z0 = p0 * self.unit; z = z0.clone(); width = self.prior * prior; amp = imgs.clamp(min=0).sqrt()[None]
        film = torch.zeros(b, N, N, device=self.dev) if film0 is None else film0.clone()
        v = torch.zeros(b, 2, device=self.dev) if v0 is None else v0[0].clone(); e = torch.zeros(b, k, 2, device=self.dev) if v0 is None else v0[1].clone()
        t = (torch.arange(k, device=self.dev) - (k - 1) / 2)[None, :, None]
        hx, hw = (torch.tensor(q, dtype=torch.float32, device=self.dev) for q in np.polynomial.hermite_e.hermegauss(nodes if spread else 1)); hw = hw / hw.sum(); J = len(hx)
        c1 = torch.zeros(len(self.unit), device=self.dev); c1[0] = 1.; ls = torch.full((b,), math.log(spread or 1.), device=self.dev)
        for i, r in enumerate(radii):
            s = torch.minimum((.030 / r) ** self.order, width); y = (z / s).clone().requires_grad_(True)
            film, v, e, ls = (q.detach().requires_grad_(True) for q in (film, v, e, ls))
            opt = torch.optim.Adam([dict(params=[y], lr=lr), dict(params=[film], lr=film_lr), dict(params=[v], lr=.03), dict(params=[e], lr=.05), dict(params=[ls], lr=.03)], betas=(.9, .99))
            m = torch.sigmoid((r - self.R) / .0006) * self.sim.mask
            n, t0 = self.plan(steps, len(radii) - i, until, k * b * J), time.time()
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n)
            for j in range(n):
                if until and j and time.time() > until: break
                if self.fast and b == 1 and not spread:
                    res = self.fast_step(y, s, z0, width, knobs, film, v, e, t, amp, m, ridge); opt.step(); sch.step(); continue
                p = (y * s / self.unit)[:, None] + knobs[None]; sh = v[:, None] * t + e
                p = p[:, None] + (ls.exp() if spread else 0 * ls)[:, None, None, None] * hx[None, :, None, None] * c1      # start, focus value, image, aberration
                pred = self.sim(p.reshape(-1, len(self.unit)), film[:, None].expand(-1, J * k, -1, -1).reshape(-1, N, N), sh[:, None].expand(-1, J, -1, -1).reshape(-1, 2)).view(b, J, k, W, W)
                pred = (pred * hw[None, :, None, None, None]).sum(1)
                res = ((pred.clamp(min=1e-6).sqrt() - amp) ** 2 * m).sum((1, 2, 3)) / m.sum() / k
                loss = res + ridge * (((y * s - z0) / width) ** 2).mean(1) + 1e-4 * (film ** 2).mean((1, 2)) + 1e-3 * (e ** 2).mean((1, 2))
                opt.zero_grad(); loss.sum().backward(); opt.step(); sch.step()
            float(res.detach().sum())      # wait for the GPU before reading the clock
            self.pace = (time.time() - t0) / (j + 1) / (k * b * J)
            z = (y * s).detach()
            if report: report(r, (z / self.unit)[int(res.argmin())])
        self.last = (v.detach(), e.detach()); self.spread = ls.exp().detach(); return z / self.unit, res.detach(), film.detach()

    def plan(self, steps, cones, until, images):
        """How many steps of this cone fit in the time that is left; at least one, also when the time is over."""
        if not until or self.pace is None: return steps
        return min(steps, 1 + int(max(0., until - time.time()) / cones / (self.pace * images)))

    def fast_step(self, y, s, z0, width, knobs, film, v, e, t, amp, m, ridge):
        """Misfit and gradients of one start without the automatic gradient; the weak penalties are the same as in fit."""
        with torch.no_grad():
            g, h = s / self.unit, (y * s - z0) / width
            res, gp, gs, gf = self.fast((y * g + knobs), (v * t[0] + e[0]), film[0], amp[0], m)
            y.grad = (gp.sum(0) * g)[None] + ridge * .2 * h * s / width
            v.grad = (gs * t[0]).sum(0)[None]
            e.grad = gs[None] + 1e-3 * e / len(knobs)
            film.grad = gf[None] + 2e-4 * film / N ** 2
        return res[None]
