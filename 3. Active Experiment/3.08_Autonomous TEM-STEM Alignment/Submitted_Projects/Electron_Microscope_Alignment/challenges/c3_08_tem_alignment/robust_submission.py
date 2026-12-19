"""Does the final version (submission.corrector, unchanged) survive a less ideal microscope? Noise, movement of the specimen and spread of focus.

python robust_submission.py own CASE...            images from our simulator, strong random films; needs torch
python robust_submission.py make FOLDER CASE...     images from abTEM, carbon atoms, film that repeats; needs abtem 1.1 (as independent_test.py)
python robust_submission.py make_steps FOLDER CASE...  as make, only the film without defects, with focus steps 1.22 times too large
python robust_submission.py solve FOLDER CASE...    runs the corrector on them; needs torch
python robust_submission.py noise FOLDER CASE...    the images "wide" made by independent_test.py (film that does not repeat), with noise

Prints one line per image series: ROB | film | condition | case | error | aligned | unexplained share of the contrast | seconds.
Error = largest phase error inside 30 mrad in units of pi/4 (below 1 = aligned). No time limit. The method is told nothing about the defects.
dose: counts per pixel of an evenly lit detector; drift: A from one image to the next (plus 20 % at random); spread: standard deviation of the focus (nm);
tilt: the image also moves in proportion to the focus step, as when the beam is tilted by this angle (1 mrad = 1 A every 100 nm)."""
import math
import sys
import time
from pathlib import Path

import numpy as np

from independent_test import AP, KINDS, LAM, OFF, RANGE, Images, aberrations, detector, film, phase

MILD = dict(dose=300, drift=.3, spread=3.)
OWN = {"ideal": {}, "dose 1000": dict(dose=1000), "dose 300": dict(dose=300), "dose 100": dict(dose=100), "dose 30": dict(dose=30),
       "drift 0.3": dict(dose=1000, drift=.3), "drift 1": dict(dose=1000, drift=1.), "tilt 0.3": dict(dose=1000, tilt=.3), "tilt 1": dict(dose=1000, tilt=1.),
       "spread 3": dict(dose=1000, spread=3.), "spread 6": dict(dose=1000, spread=6.), "all mild": MILD}
SERIES = {"3 nm": (30., {}), "3 nm, drift 0.3": (30., dict(drift=.3)), "3 nm, spread 3": (30., dict(spread=3.)), "3 nm, drift and spread": (30., dict(drift=.3, spread=3.)), "10 nm": (100., {})}
DOSES = {"3 nm": (0, 1000, 300), "3 nm, drift 0.3": (10000,), "3 nm, spread 3": (10000,), "3 nm, drift and spread": (1000,), "10 nm": (0,)}


def shifts(rng, drift=0., tilt=0., **_):
    """Movement of the film in each image, A."""
    k, (a, b) = len(OFF), rng.random(2) * 2 * math.pi
    return drift * (np.arange(k) - (k - 1) / 2)[:, None] * [math.cos(a), math.sin(a)] + .2 * drift * rng.normal(size=(k, 2)) + tilt * np.array(OFF)[:, None] / 100 * [math.cos(b), math.sin(b)]


def focuses(spread=0., n=12, **_):
    """Focus values (nm) of equal weight that stand for a normal spread."""
    from scipy.stats import norm
    return spread * norm.ppf((np.arange(n) + .5) / n) if spread else [0.]


def noisy(x, dose, rng): return (rng.poisson(np.clip(x, 0, None) * dose) / dose).astype("f4") if dose else x.astype("f4")


def check(name, cond, c, x, true):
    """The submission's corrector on one series."""
    import submission as sub
    import torch
    from ronch_sim import Ronchigram
    sub.BUDGET_S = 1e4; sub.T0 = t = time.time(); m = Ronchigram("cpu").mask.numpy()
    _, best, res = sub.corrector(Images(x)); p = best.cpu().numpy().astype(float)[:10]
    u = np.linspace(-.03, .03, 121); ty, tx = np.meshgrid(u, u, indexing="ij"); e = np.abs(phase(p - true, tx, ty)[np.hypot(tx, ty) <= .03]).max() / (math.pi / 4)
    print(f"ROB|{name}|{cond}|{c}|{e:.2f}|{int(e <= 1)}|{res / np.sqrt(np.clip(x, 0, None))[:, m].var(1).mean():.3f}|{time.time() - t:.0f}", flush=True)


def own(*cases):
    import torch
    from ronch_sim import Ronchigram
    from drift_solver import Shifted
    dev = "cuda" if torch.cuda.is_available() else "cpu"; sim = Shifted(dev); T = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=dev)
    for c in map(int, cases):
        rng = np.random.default_rng(7000 + c); p = (rng.random(10) * 2 - 1) * RANGE; torch.manual_seed(7000 + c); f = sim.film(1)
        for cond, kw in OWN.items():
            r = np.random.default_rng(8000 + c); s = T(shifts(r, **kw)); z = focuses(**kw); x = 0
            for d in z:
                q = np.repeat(p[None], len(OFF), 0); q[:, 0] += np.array(OFF) + d
                with torch.no_grad(): x = x + sim(T(q), f.expand(len(OFF), -1, -1), s) / len(z)
            check("own", cond, c, noisy(x.cpu().numpy(), kw.get("dose", 0), r), p)


def make(folder, *cases):
    import abtem
    import independent_test as I
    abtem.config.set({"scheduler": "synchronous", "progress_bar.enabled": False}); far = lambda w: np.fft.fftshift(np.abs(np.fft.fft2(w)) ** 2); L, n = KINDS["tile"]
    for c in map(int, cases):
        for j, (name, (thick, kw)) in enumerate(SERIES.items()):
            t = time.time(); rng = np.random.default_rng(5000 + c); p = (rng.random(10) * 2 - 1) * RANGE; I.THICK = thick      # the same misalignment and, at 3 nm, the same film
            V = abtem.Potential(film(L, rng), gpts=n, slice_thickness=5, parametrization="lobato", projection="infinite").build(lazy=False); s = shifts(np.random.default_rng(8000 + c), **kw); z = focuses(**kw); X = []
            for o, (sx, sy) in zip(OFF, s):
                im = 0
                for d in z:
                    q = p.copy(); q[0] += o + d; b = abtem.Probe(energy=200e3, semiangle_cutoff=AP * 1e3, gpts=n, extent=L, **aberrations(q)).build(scan=[(L / 2 - sx, L / 2 - sy)], lazy=False)
                    if not len(X) and d == z[0]: v = detector(far(np.squeeze(b.array)), L); flat = v[v > .9 * v.max()].mean()
                    im = im + detector(far(np.squeeze(b.multislice(V).array)), L) / flat / len(z)
                X.append(im)
            np.savez(Path(folder) / f"rob{j}_{c}.npz", x=np.stack(X).astype("f4"), p=p); print(f"MADE|{name}|{c}|{time.time() - t:.0f} s", flush=True)


def make_steps(folder, *cases, scale=1.22):
    """The 3 nm film that repeats, without defects, but with true focus steps of scale times the set ones (measured on one microscope by Lorenzen et al. 2025)."""
    global OFF, SERIES
    OFF, SERIES = tuple(scale * o for o in OFF), {"3 nm": SERIES["3 nm"]}; tmp = Path(folder) / "steps"; tmp.mkdir(exist_ok=True); make(tmp, *cases)
    for c in cases: (tmp / f"rob0_{c}.npz").replace(Path(folder) / f"steps_{c}.npz")


def solve(folder, *cases):
    for c in map(int, cases):
        for j, (name, (thick, _)) in enumerate(SERIES.items()):
            d = np.load(Path(folder) / f"rob{j}_{c}.npz"); true = d["p"] + thick / 20 * np.eye(10)[0]      # the focus is counted from the middle of the film
            for dose in DOSES[name]: check("abTEM " + name, f"dose {dose}" if dose else "no noise", c, noisy(d["x"], dose, np.random.default_rng(8500 + c)), true)


def noise(folder, *cases):
    for c in map(int, cases):
        d = np.load(Path(folder) / f"wide_{c}.npz")
        for dose in (1000,): check("abTEM 3 nm, not repeating", f"dose {dose}", c, noisy(d["x"], dose, np.random.default_rng(8500 + c)), d["p"] + 1.5 * np.eye(10)[0])


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
