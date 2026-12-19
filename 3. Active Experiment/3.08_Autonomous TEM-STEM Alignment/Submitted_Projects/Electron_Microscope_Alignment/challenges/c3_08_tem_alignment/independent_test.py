"""Does the corrector method work on Ronchigrams from a simulator that is not ours and not TEM-view? Images from abTEM (Madsen & Susi 2021): a real
arrangement of carbon atoms, published atomic potentials, the beam followed slice by slice through the thickness. Ours: one flat phase screen.

python independent_test.py make FOLDER KIND CASE...   needs abtem 1.1; writes the images (no torch)
python independent_test.py solve FOLDER KIND CASE...  needs torch and coarse8.pt; runs submission.corrector as it is, prints the errors (IND), then the error of
                                                 a fit started at the true values (TRUE): it tells a failed search from a wrong model

Kinds: "tile", a 9.9 nm piece of film repeated without end, as TEM-view and our fit assume; "wide", a 40 nm field in which nothing repeats, as in a microscope
(the defocused beam is up to 30 nm wide); "rest" and "rest4": wide, with aberrations that TEM-view does not have left in the beam (see leftover).
Error = largest phase error inside 30 mrad in units of pi/4 (below 1 = aligned); the focus is counted from the middle of the film."""
import math
import sys
from pathlib import Path

import numpy as np

LAM = 12.2643 / math.sqrt(200e3 * (1 + 0.978476e-6 * 200e3)); AP, W = .045, 256                     # wavelength (A), aperture (rad), detector pixels
OFF = (-300, -200, -100, -50, 50, 100, 200, 300, -250, -150, -25, 0, 25, 150, 250, 350)              # nm, as submission.py
RANGE = np.array([40, 60, 118, 118, 2520, 2520, 2520, 2520, 15, 15.])                               # C1 nm, C3 um, A1, B2, A2 nm, A3 um (x and y)
TILE = 512 * LAM / .13; KINDS = {"tile": (TILE, 800), **dict.fromkeys(("wide", "rest", "rest4"), (4 * TILE, 3200))}; THICK = 30.          # width (A), pixels (abTEM keeps 2/3 of the sampled angles: 67 mrad here); film thickness (A)


def aberrations(p):
    """Our ten numbers in abTEM's names (A, rad)."""
    pol = lambda x, y, n: (math.hypot(x, y), math.atan2(y, x) / n)
    (a1, f1), (b2, f2), (a2, f3), (a3, f4) = pol(p[2], p[3], 2), pol(p[4], p[5], 1), pol(p[6], p[7], 3), pol(p[8], p[9], 4)
    return dict(C10=p[0] * 10, C30=p[1] * 1e4, C12=a1 * 10, phi12=f1, C21=3 * b2 * 10, phi21=f2, C23=a2 * 10, phi23=f3, C34=a3 * 1e4, phi34=f4)


def phase(p, tx, ty):
    """Phase of the ten numbers (rad) at the angles tx, ty: the definition used for the score."""
    r, f, k = np.hypot(tx, ty), np.arctan2(ty, tx), 2 * math.pi / LAM
    return k * (.5 * r ** 2 * 10 * (p[0] + p[2] * np.cos(2 * f) + p[3] * np.sin(2 * f)) + r ** 3 * 10 * (p[4] * np.cos(f) + p[5] * np.sin(f))
                + r ** 3 / 3 * 10 * (p[6] * np.cos(3 * f) + p[7] * np.sin(3 * f)) + .25 * r ** 4 * 1e4 * (p[1] + p[8] * np.cos(4 * f) + p[9] * np.sin(4 * f)))


def leftover(kind, c):
    """Aberrations outside the ten, x and y parts drawn with these standard deviations: axial star 1 um, fourth order 10 um, fifth order 1 mm, in Krivanek's
    definition (phase C r^(n+1) / (n+1)). rest4: the same numbers read in Haider's definition of star, B4 and D4, which makes them 4, 5 and 5 times larger."""
    if not kind.startswith("rest"): return {}
    g = np.random.default_rng(9000 + c).normal(size=(6, 2)); q = {}; big = kind == "rest4"
    for (n, w, s), (x, y) in zip(((3, 2, 1e4 * (4 if big else 1)), (4, 1, 1e5 * (5 if big else 1)), (4, 3, 1e5 * (5 if big else 1)), (4, 5, 1e5), (5, 0, 1e7), (5, 6, 1e7)), g):
        q |= {f"C{n}{w}": s * math.hypot(x, y), f"phi{n}{w}": math.atan2(y, x) / w} if w else {f"C{n}{w}": s * x}
    return q


def rest_phase(q, tx, ty):
    r, f = np.hypot(tx, ty), np.arctan2(ty, tx); out = 0 * r
    for k, v in q.items():
        if k[0] == "C": n, w = int(k[1]), int(k[2]); out = out + 2 * math.pi / LAM * v * r ** (n + 1) / (n + 1) * np.cos(w * (f - q.get("phi" + k[1:], 0.)))
    return out


def film(L, rng):
    """Random carbon atoms, 2.0 g/cm3, none closer than 1.3 A, periodic at the sides."""
    from ase import Atoms
    from scipy.spatial import cKDTree
    n = int(2.0 * .6022 / 12.011 * L * L * THICK); box = np.array([L, L, 1e4]); x = np.zeros((0, 3))
    while len(x) < n:
        x = np.concatenate([x, rng.random((n - len(x), 3)) * [L, L, THICK]]); drop = np.unique(cKDTree(x, boxsize=box).query_pairs(1.3, output_type="ndarray").max(1, initial=-1)); x = np.delete(x, drop[drop >= 0], 0)
    return Atoms("C" * n, positions=x, cell=[L, L, THICK], pbc=True)


def detector(q, L):
    """abTEM's far field (axis 0 = x, zero angle in the middle) on the detector: each pixel is the mean of 4 x 4 points read between the calculated ones."""
    from scipy.ndimage import map_coordinates
    u = ((np.arange(4 * W) + .5) / (4 * W) * 2 - 1) * AP * 1.08 / LAM * L + q.shape[0] // 2; y, x = np.meshgrid(u, u, indexing="ij")
    return map_coordinates(q, [x, y], order=1).reshape(W, 4, W, 4).mean((1, 3))


def make(folder, kinds, cases):
    import abtem
    abtem.config.set({"scheduler": "synchronous", "progress_bar.enabled": False}); far = lambda w: np.fft.fftshift(np.abs(np.fft.fft2(w)) ** 2)
    for c in cases:
        for kind in kinds:
            (L, n), more = KINDS[kind], leftover(kind, c)
            rng = np.random.default_rng(5000 + c); p = (rng.random(10) * 2 - 1) * RANGE; slices = abtem.Potential(film(L, rng), gpts=n, slice_thickness=5, parametrization="lobato", projection="infinite").build(lazy=False); X = []
            for o in OFF:
                q = p.copy(); q[0] += o; beam = abtem.Probe(energy=200e3, semiangle_cutoff=AP * 1e3, gpts=n, extent=L, **aberrations(q), **more); beam = beam.build(scan=[(L / 2, L / 2)], lazy=False)
                a = np.squeeze(beam.array)
                if o == OFF[0]:      # the definitions agree? the phase of abTEM's beam against ours, away from the edge of the aperture
                    k = np.fft.fftfreq(n, L / n) * LAM; kx, ky = np.meshgrid(k, k, indexing="ij"); z = np.fft.fft2(a) * np.exp(1j * (phase(q, kx, ky) + rest_phase(more, kx, ky))) * np.exp(2j * np.pi * (kx + ky) / LAM * L / 2); z = z[np.hypot(kx, ky) < .04]; agree = abs(z.mean()) / abs(z).mean()
                    flat = detector(far(a), L); flat = flat[flat > .9 * flat.max()].mean()      # image without specimen: the unit of intensity
                X.append(detector(far(np.squeeze(beam.multislice(slices).array)), L) / flat)
            np.savez(Path(folder) / f"{kind}_{c}.npz", x=np.stack(X).astype("f4"), p=p); print(f"MADE|{kind}|{c}|definitions agree {agree:.6f}|contrast {np.std(X[11][96:160, 96:160]):.3f}", flush=True)


class Images:
    """The only thing the submission sees: recorded images at the requested focus."""
    def __init__(self, x): self.x, self.o = x, 0
    def set(self, defocus_nm): self.o = defocus_nm
    def aberrations(self, **k): pass
    def acquire(self): return type("Image", (), {"arrays": {"pattern": self.x[OFF.index(self.o)]}})


def solve(folder, kinds, cases):
    import time
    import submission as sub
    import torch
    from drift_solver import DriftSolver
    sub.BUDGET_S = 1e4      # no clock here: the question is the physics, not the speed of the computer
    dev = "cuda" if torch.cuda.is_available() else "cpu"; S = DriftSolver(dev); knobs = torch.zeros(16, 10, device=dev); knobs[:, 0] = torch.tensor(OFF, dtype=torch.float32)
    u = np.linspace(-.03, .03, 121); ty, tx = np.meshgrid(u, u, indexing="ij"); m = np.hypot(tx, ty) <= .03; err = lambda d: np.abs(phase(d, tx, ty)[m]).max() / (math.pi / 4)
    for c in cases:
        for kind in kinds:
            d = np.load(Path(folder) / f"{kind}_{c}.npz"); true = d["p"] + THICK / 20 * np.eye(10)[0]; more = rest_phase(leftover(kind, c), tx, ty); size = lambda v: np.abs(v[m]).max() / (math.pi / 4)
            for star in (False, True)[:1 + kind.startswith("rest")]:
                sub.T0 = t = time.time(); log = []; rough, best, res = sub.corrector(Images(d["x"]), log, star); best = best.cpu().numpy().astype(float); p, s3 = best[:10], best[10:]; e = err(p - true)
                beam = size(phase(p - true, tx, ty) - more)      # what stays in the beam once the ten knobs are set: our error and the aberrations without a knob
                print(f"IND|{kind}{'+star' * star}|{c}|start {err(true):.1f}|network {err(rough[0].cpu().numpy()[:10] - true):.2f}|final {e:.2f}|aligned {int(e <= 1)}|score {100 if e <= 1 else 100 * math.exp(-((e - 1) / 3) ** 2):.0f}|residual {res:.5f}|rest alone {size(more):.2f}|beam {beam:.2f}|star found, true {np.round(s3, 2).tolist()} {[round(leftover(kind, c)['C32'] / 1e4 * f(2 * leftover(kind, c)['phi32']), 2) for f in (math.cos, math.sin)] if star else ''}|{time.time() - t:.0f} s|{np.round(p - true, 2).tolist()}", flush=True)
            if kind in ("tile", "wide"):      # started at the answer: does the model stay there? It tells a failed search from a wrong model
                q, r, _ = S.fit(torch.tensor(d["x"], device=dev), knobs, torch.tensor(true, dtype=torch.float32, device=dev)[None], prior=.1, radii=(.020, .030, .045), steps=150, lr=.05, film_lr=.005)
                print(f"TRUE|{kind}|{c}|{err(q[0].cpu().numpy() - true):.2f}|residual {float(r[0]):.5f}", flush=True)


if __name__ == "__main__": globals()[sys.argv[1]](sys.argv[2], sys.argv[3].split(","), [int(c) for c in sys.argv[4:]])
