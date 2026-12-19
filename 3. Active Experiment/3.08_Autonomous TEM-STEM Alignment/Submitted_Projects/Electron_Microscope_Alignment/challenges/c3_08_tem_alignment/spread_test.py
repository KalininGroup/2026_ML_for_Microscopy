"""A spread of focus (3-9 nm) in the images: the ordinary fit ends wrong and does not notice. Can a second fit that includes the spread repair it, and from where must it start?
python spread_test.py PART OF CASES -> 'SPR condition case | ordinary error residual | variant error residual fitted-spread seconds ...'"""
import sys, time
import robust as R
from robust import *
REPAIR = {"polish": dict(prior=.3, radii=(.045, .045), steps=200, lr=.05), "open 20-45": dict(prior=.5, radii=(.020, .027, .035, .045), steps=100, lr=.15), "open 10-45": dict(prior=.5, radii=(.010, .015, .020, .027, .035, .045), steps=100, lr=.3)}
part, of, cases = map(int, sys.argv[1:4]); sim = Shifted(DEV); net = Net(8).to(DEV).eval(); net.load_state_dict(torch.load(WEIGHTS, map_location=DEV, weights_only=True)["net"]); B = Plus(DEV); knobs = torch.zeros(16, 10, device=DEV); knobs[:, 0] = OFF
u = torch.linspace(-.03, .03, 121, device=DEV); ty, tx = torch.meshgrid(u, u, indexing="ij"); H = (basis(tx, ty) * (torch.hypot(tx, ty) <= .03)).flatten(1)
for c in range(part, cases, of):
    for name, kw in (("6 nm", dict(spread=6., dose=1000)), ("9 nm", dict(spread=9., dose=1000)), ("3 nm", dict(spread=3., dose=1000)), ("4 nm + drift 0.3", dict(spread=4., dose=300, drift=.3, jump=.06, source=.2))):
        torch.manual_seed(2000 + c); p = (torch.rand(10, device=DEV) * 2 - 1) * RANGE.to(DEV); film = sim.film(1); x = images(sim, p, film, **kw); err = lambda q: float(((q - p) @ H).abs().max() / (math.pi / 4))
        torch.manual_seed(0); q, r = solve(B, net, x, knobs, GOOD, True); s = f"SPR|{name}|{c}|{err(q):.2f} {r:.4f}"
        for lab, o in REPAIR.items(): t = time.time(); a, b, _ = B.fit(x, knobs, q[None], spread=4., **o); s += f"|{lab} {err(a[0]):.2f} {float(b[0]):.4f} {float(B.spread[0]):.1f}nm {time.time()-t:.0f}s"
        print(s, flush=True)
