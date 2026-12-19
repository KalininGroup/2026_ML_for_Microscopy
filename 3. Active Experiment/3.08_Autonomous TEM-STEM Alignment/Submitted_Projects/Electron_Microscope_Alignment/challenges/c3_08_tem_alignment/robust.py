"""Does the corrector method survive a less ideal microscope? Random films and hidden aberrations over the challenge's full range, our simulator, with
shot noise, specimen drift between images, a source that is not a point, and a spread of focus. The solver is told none of it, except its '+' version:
residual threshold raised by the shot noise it can compute from the counts, and one drift velocity plus a small jump per image fitted with the rest.
python robust.py PART OF CASES   -> lines 'ROB condition solver errors...'; error = largest phase error inside 30 mrad in units of pi/4 (below 1 = aligned)"""
import math, os, sys, time
import torch
from model import Net
from ronch_sim import RANGE, basis, standardise
from solver import Solver
from drift_solver import DriftSolver as Plus, Shifted
DEV = "cuda"; OFF = torch.tensor([-300, -200, -100, -50, 50, 100, 200, 300, -250, -150, -25, 0, 25, 150, 250, 350.], device=DEV); GOOD = 1.2e-2
WEIGHTS = os.environ.get("W308", "../../outputs/3.08/coarse8.pt")


def solve(S, net, imgs, knobs, good, plus, full=False):
    """full = as submission.py: later starts also try other drifts, and what stays unexplained is fitted again with a spread of focus."""
    with torch.no_grad(): m = torch.asinh(net(standardise(imgs[None, :8], S.sim.mask))[0]) * S.prior
    best, res = None, 9.; film = mv = None
    for spread in (0., .08, .15, .25):
        b = 1 if spread == 0 else 6; p0 = (m + torch.randn(b, 10, device=DEV) * S.prior * spread) / S.unit; kw = dict(v0=(torch.randn(b, 2, device=DEV) * .6, torch.zeros(b, len(knobs), 2, device=DEV))) if full and spread else {}
        p, r, f = S.fit(imgs, knobs, p0, prior=.5, radii=(.010, .015, .020, .027, .035, .045), steps=100, lr=.3, b=b, **kw); i = int(r.argmin())
        if float(r[i]) < res: best, film, res = p[i], f[i:i+1], float(r[i]); mv = tuple(q[i:i+1] for q in S.last) if plus else None
        if res < good: break
    if res < 2 * good:
        p, r, _ = S.fit(imgs, knobs, best[None], prior=.1, radii=(.045, .045), steps=200, lr=.05, film0=film, **(dict(v0=mv) if plus else {}))
        if float(r[0]) < res: best, res = p[0], float(r[0])
    if full and res > 8e-4 + good - GOOD:
        p, r, _ = S.fit(imgs, knobs, best[None], prior=.5, radii=(.010, .015, .020, .027, .035, .045), steps=100, lr=.3, spread=4.)
        if float(r[0]) < .8 * res: best, res = p[0], float(r[0])
    return best, res


def images(sim, p, film, dose=0, drift=0., source=0., spread=0., jump=0.):
    """dose: counts per pixel of an evenly lit detector (0 = no noise); drift: A from one image to the next, constant direction; jump: random part; source: A sd; spread: nm sd."""
    k = len(OFF); q = p[None].repeat(k, 1); q[:, 0] += OFF; a = torch.rand(1, device=DEV) * 2 * math.pi; t = torch.arange(k, device=DEV) - (k - 1) / 2; s = drift * t[:, None] * torch.stack([a.cos(), a.sin()], 1) + jump * torch.randn(k, 2, device=DEV)
    n = 24 if source or spread else 1; x = 0
    for _ in range(n): g = q.clone(); g[:, 0] += spread * torch.randn(k, device=DEV); x = x + sim(g, film.expand(k, -1, -1), s + source * torch.randn(k, 2, device=DEV)) / n
    return torch.poisson(x * dose) / dose if dose else x


COND = {"ideal": {}, **{f"dose {d}": dict(dose=d) for d in (1000, 300, 100, 30)}, **{f"drift {d} A": dict(drift=d, jump=.2 * d, dose=1000) for d in (.1, .3, 1.)}, **{f"source {s} A": dict(source=s, dose=1000) for s in (.2, .4)}, **{f"focus spread {s} nm": dict(spread=s, dose=1000) for s in (3., 6.)}, "all mild": dict(dose=300, drift=.3, jump=.06, source=.2, spread=3.)}

if __name__ == "__main__":
    if len(sys.argv) > 5: COND = {k: v for k, v in COND.items() if any(q in k for q in sys.argv[5].split(","))}
    part, of, cases = map(int, sys.argv[1:4]); sim = Shifted(DEV); net = Net(8).to(DEV).eval(); net.load_state_dict(torch.load(WEIGHTS, map_location=DEV, weights_only=True)["net"]); A, B = Solver(DEV), Plus(DEV); knobs = torch.zeros(16, 10, device=DEV); knobs[:, 0] = OFF
    u = torch.linspace(-.03, .03, 121, device=DEV); ty, tx = torch.meshgrid(u, u, indexing="ij"); H = (basis(tx, ty) * (torch.hypot(tx, ty) <= .03)).flatten(1)
    for c in range(part, cases, of):
        for name, kw in COND.items():
            torch.manual_seed(1000 + c); p = (torch.rand(10, device=DEV) * 2 - 1) * RANGE.to(DEV); film = sim.film(1); x = images(sim, p, film, **kw)
            for lab, S, g in (("plain", A, GOOD), ("plus", B, GOOD + (.25 / kw["dose"] if kw.get("dose") else 0)), ("full", B, GOOD + (.25 / kw["dose"] if kw.get("dose") else 0))):
                if len(sys.argv) > 4 and lab not in sys.argv[4].split(","): continue
                torch.manual_seed(0); t = time.time(); q, r = solve(S, net, x, knobs, g, lab != "plain", lab == "full"); err = float(((q - p) @ H).abs().max() / (math.pi / 4)); print(f"ROB|{name}|{lab}|{c}|{err:.3f}|{r:.4f}|{int(r < 2 * g)}|{time.time() - t:.0f}", flush=True)
