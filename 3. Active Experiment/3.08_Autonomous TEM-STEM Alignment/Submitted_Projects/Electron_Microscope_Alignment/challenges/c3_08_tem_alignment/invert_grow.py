"""Widen the capture range: fit the centre of the Ronchigram first (small angles, small phases), then open the aperture."""
import sys, time, torch
from ronch_sim import Ronchigram, RANGE, UNIT
from scenarios_score import phase_error
torch.manual_seed(2); dev = "cuda"; sim = Ronchigram(); unit = UNIT.to(dev)
W = 256; u = ((torch.arange(W, device=dev) + .5) / W * 2 - 1) * .045 * 1.08; R = torch.hypot(*torch.meshgrid(u, u, indexing="ij"))
order = torch.tensor([2, 4, 2, 2, 3, 3, 3, 3, 4, 4.], device=dev)

def fit(imgs, knobs, p0, radii=(.010, .015, .020, .027, .035, .045), steps=150, lr=.3):
    z = (p0 * unit).clone(); film = torch.zeros(1, 512, 512, device=dev); hist = []
    for r in radii:
        scale = (.030 / r) ** order                        # work in phase units at the edge of the current cone
        y = (z / scale).clone().requires_grad_(True); film = film.detach().requires_grad_(True)
        opt = torch.optim.Adam([{"params": [y], "lr": lr}, {"params": [film], "lr": .03}], betas=(.9, .99))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0); m = torch.sigmoid((r - R) / .0006) * sim.mask
        for _ in range(steps):
            pred = sim(y * scale / unit + knobs, film.expand(len(knobs), -1, -1))
            loss = ((pred.clamp(min=1e-6).sqrt() - imgs.clamp(min=0).sqrt()) ** 2 * m).sum() / m.sum() / len(knobs)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        z = (y * scale).detach(); hist.append(loss.item())
    return z / unit, hist

if __name__ == "__main__":
    k = 16
    for name, offs in (("wide", torch.linspace(-200, 200, k)), ("far", torch.cat([torch.linspace(-300, -100, k // 2), torch.linspace(100, 300, k // 2)]))):
        knobs = torch.zeros(k, 10, device=dev); knobs[:, 0] = offs
        for err in (2, 5, 15, None):
            out = []; t = time.time()
            for rep in range(4):
                p = (torch.rand(1, 10, device=dev) * 2 - 1) * RANGE.to(dev); film = sim.film(1)
                x = sim(p + knobs, film.expand(k, -1, -1)); x = torch.poisson(x * 300) / 300
                p0 = p + torch.randn(1, 10, device=dev) * err / unit if err else torch.zeros_like(p)
                q, h = fit(x, knobs, p0); out.append((phase_error(p0 - p), phase_error(q - p), h[-1]))
            print(name, "start", err or "from zero", "  ".join(f"{a:.0f}->{b:.2f} ({l:.0e})" for a, b, l in out), f"{(time.time()-t)/4:.0f}s", flush=True)
