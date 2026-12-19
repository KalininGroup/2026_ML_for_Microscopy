"""Can aberrations be refined by physics alone? Fit film and aberrations together to images taken at known knob changes.

Random films and shot noise. Starts from an estimate that is wrong by a chosen amount, to find how good the coarse
estimate must be."""
import time, torch
from ronch_sim import Ronchigram, RANGE, UNIT
torch.manual_seed(1); dev = "cuda"; sim = Ronchigram(); unit = UNIT.to(dev)

def fit(imgs, knobs, p0, steps=400, lr=.05):
    """imgs k x W x W, knobs k x 10 (known changes), p0 starting estimate. Returns refined p."""
    y = (p0 * unit).clone().requires_grad_(True); film = torch.zeros(1, 512, 512, device=dev, requires_grad=True)
    opt = torch.optim.Adam([{"params": [y], "lr": lr}, {"params": [film], "lr": .02}], betas=(.9, .99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        pred = sim(y / unit + knobs, film.expand(len(knobs), -1, -1))
        loss = ((pred.clamp(min=1e-6).sqrt() - imgs.clamp(min=0).sqrt()) ** 2 * sim.mask).mean() + 1e-7 * (film ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return y.detach() / unit, loss.item()

from scenarios_score import phase_error, score
k = 12; knobs = torch.zeros(k, 10, device=dev); knobs[:, 0] = torch.linspace(-120, 120, k)
for err in (.5, 2, 5, 15):           # start error per term, in pi/4 units at 30 mrad
    for size in (0.05, 1.):          # size of the true aberrations, as a fraction of the hidden range
        out = []; t = time.time()
        for rep in range(3):
            p = (torch.rand(1, 10, device=dev) * 2 - 1) * RANGE.to(dev) * size; film = sim.film(1)
            x = sim(p + knobs, film.expand(k, -1, -1)); x = torch.poisson(x * 300) / 300
            p0 = p + torch.randn(1, 10, device=dev) * err / unit
            q, l = fit(x, knobs, p0); out.append((phase_error(p0 - p), phase_error(q - p), l))
        print(f"start err {err:4} size {size}: " + "  ".join(f"E {a:.1f}->{b:.2f} (loss {l:.1e})" for a, b, l in out), f"{(time.time()-t)/3:.0f}s each", flush=True)
