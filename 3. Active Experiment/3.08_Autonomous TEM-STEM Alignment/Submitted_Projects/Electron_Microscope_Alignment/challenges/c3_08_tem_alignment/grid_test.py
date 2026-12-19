"""A specimen that moves 1 A per image defeats the drift fit: its starting movements are too few for such a narrow valley. Try a fine grid of movements with the smallest cone only, where a fit is
cheap, and carry the best ones on.   python grid_test.py PART OF FIRST LAST [CONDITIONS]   -> lines 'GRID condition case error residual seconds' """
import math, sys, time
import torch
from model import Net
from ronch_sim import RANGE, basis, standardise
from drift_solver import DriftSolver, Shifted
from robust import COND, DEV, OFF, WEIGHTS, images


def grid_fit(S, net, imgs, knobs, vmax=1.6, gap=.2, keep=8, log=False, truth=None):
    with torch.no_grad(): m = torch.asinh(net(standardise(imgs[None, :8], S.sim.mask))[0]) * S.prior
    g = torch.arange(-vmax, vmax + 1e-6, gap, device=DEV); V = torch.stack(torch.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2); V = V[V.norm(dim=1) <= vmax]; P, R, F, VV, EE = [], [], [], [], []
    for v in V.split(40):
        b = len(v); p, r, f = S.fit(imgs, knobs, (m / S.unit).expand(b, -1), prior=.5, radii=(.010, .015), steps=80, lr=.3, b=b, v0=(v, torch.zeros(b, len(knobs), 2, device=DEV))); P.append(p); R.append(r); F.append(f); VV.append(S.last[0]); EE.append(S.last[1])
    P, R, F, VV, EE = map(torch.cat, (P, R, F, VV, EE)); o = R.argsort()[:keep]
    if log: print("   start grid", len(V), "best movements", [tuple(round(float(x), 2) for x in VV[i]) for i in o[:4]], "residuals", R[o[:4]].tolist(), "true", truth, flush=True)
    p, r, f = S.fit(imgs, knobs, P[o], prior=.5, radii=(.015, .020, .027, .035, .045), steps=100, lr=.3, film0=F[o], b=keep, v0=(VV[o], EE[o])); i = int(r.argmin()); mv = tuple(q[i:i + 1] for q in S.last)
    q, s, _ = S.fit(imgs, knobs, p[i][None], prior=.1, radii=(.045, .045), steps=200, lr=.05, film0=f[i:i + 1], v0=mv)
    return (q[0], float(s[0])) if float(s[0]) < float(r[i]) else (p[i], float(r[i]))


if __name__ == "__main__":
    part, of, a, b = map(int, sys.argv[1:5]); C = {k: v for k, v in {**COND, "drift 0.6 A": dict(drift=.6, jump=.12, dose=1000), "drift 1.5 A": dict(drift=1.5, jump=.3, dose=1000)}.items() if k in (sys.argv[5] if len(sys.argv) > 5 else "drift 1.0 A").split(",")}
    sim = Shifted(DEV); net = Net(8).to(DEV).eval(); net.load_state_dict(torch.load(WEIGHTS, map_location=DEV, weights_only=True)["net"]); S = DriftSolver(DEV); knobs = torch.zeros(16, 10, device=DEV); knobs[:, 0] = OFF
    u = torch.linspace(-.03, .03, 121, device=DEV); ty, tx = torch.meshgrid(u, u, indexing="ij"); H = (basis(tx, ty) * (torch.hypot(tx, ty) <= .03)).flatten(1)
    for c in range(a + part, b, of):
        for name, kw in C.items():
            torch.manual_seed(1000 + c); p = (torch.rand(10, device=DEV) * 2 - 1) * RANGE.to(DEV); film = sim.film(1); st = torch.get_rng_state(), torch.cuda.get_rng_state(); x = images(sim, p, film, **kw)
            torch.cuda.set_rng_state(st[1]); th = torch.rand(1, device=DEV) * 2 * math.pi; tr = (round(float(kw.get("drift", 0) * th.cos()), 2), round(float(kw.get("drift", 0) * th.sin()), 2))
            torch.manual_seed(0); t = time.time(); q, r = grid_fit(S, net, x, knobs, log=True, truth=tr); err = float(((q - p) @ H).abs().max() / (math.pi / 4)); print(f"GRID|{name}|{c}|{err:.3f}|{r:.4f}|{time.time() - t:.0f}", flush=True)
