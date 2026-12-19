"""From no knowledge at all: start the fit in a 4 mrad cone, where even the largest hidden errors are small phases."""
import time, torch
from invert_grow import fit, sim, dev, unit, RANGE, phase_error
torch.manual_seed(3)
plans = {"4mrad": (.004, .006, .008, .011, .015, .020, .027, .035, .045), "3mrad": (.003, .0045, .006, .008, .011, .015, .020, .027, .035, .045)}
for k, span in ((16, 300), (24, 400), (10, 300)):
    o = torch.linspace(-span, span, k); knobs = torch.zeros(k, 10, device=dev); knobs[:, 0] = o
    for n, radii in plans.items():
        for lr in (.1, .3):
            torch.manual_seed(5); out = []; t = time.time()
            for rep in range(8):
                p = (torch.rand(1, 10, device=dev) * 2 - 1) * RANGE.to(dev); film = sim.film(1)
                x = sim(p + knobs, film.expand(k, -1, -1)); x = torch.poisson(x * 300) / 300
                q, h = fit(x, knobs, torch.zeros_like(p), radii=radii, steps=100, lr=lr); out.append((phase_error(q - p), h[-1]))
            print(f"{k} images +-{span} nm, {n}, lr {lr}: solved {sum(e < 1 for e, _ in out)}/8 ", " ".join(f"{e:.2f}" for e, _ in out), f"{(time.time()-t)/8:.0f}s", flush=True)
