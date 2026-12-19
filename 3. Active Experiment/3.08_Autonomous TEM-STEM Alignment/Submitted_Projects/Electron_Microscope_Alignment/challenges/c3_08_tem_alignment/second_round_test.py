"""Both rounds of submission.corrector on a simulated microscope that answers its knobs: carbon film that does not repeat, multislice on abTEM's potentials (sim2.py).
python second_round_test.py [--limit] FILM CASE...   FILM: A (3 nm, no defects) or B (5 nm, noise, movement, focus spread); films made first, in this folder: make_potentials.py pot 30 CASE... and make_potentials.py potB 50 CASE... The program sees only images; the error is read from the knobs it has set, after round 1 (image 17 is asked for) and at the end.
--limit: with the program's own limit of 270 s, as in the official scorer (one case per call: the time to load the libraries counts). Without it there is no time limit.
ROUND | film | case | start | after round 1 | unexplained | after round 2 | unexplained | images | seconds | errors of the ten, round 1 | round 2"""
import time
BORN = time.time()
import math, sys
import numpy as np, torch
import submission as sub
from independent_test import phase
from robust_submission import focuses, noisy, shifts
from ronch_sim import Ronchigram
from sim2 import Wide
FILMS = {"A": ("pot", {}), "B": ("potB", dict(dose=3000, drift=.3, spread=3.))}
u = np.linspace(-.03, .03, 121); ty, tx = np.meshgrid(u, u, indexing="ij"); ins = np.hypot(tx, ty) <= .03; err = lambda d: np.abs(phase(d, tx, ty)[ins]).max() / (math.pi / 4)
xy = lambda v, n: [v[0] * math.cos(n * math.radians(v[1])), v[0] * math.sin(n * math.radians(v[1]))]


class Scope:
    def __init__(self, pot, c, kw, scale=1.):
        self.M = Wide(pot, "cuda" if torch.cuda.is_available() else "cpu"); self.p = np.load(pot)["p"]; self.kw, self.scale = kw, scale; self.k = np.zeros(10); self.n = 0; self.after1 = None; self.sec1 = 0; self.t = time.time()
        self.s = np.concatenate([shifts(np.random.default_rng(8000 + 10000 * j + c), **kw) if kw.get("drift") else np.zeros((16, 2)) for j in (0, 1)]); self.z = focuses(**kw); self.g = np.random.default_rng(8500 + c); self.sig = []; self.m = Ronchigram("cpu").mask.numpy()
    def set(self, defocus_nm): self.k[0] = defocus_nm
    def aberrations(self, Cs_um=0., A1=(0, 0), B2=(0, 0), A2=(0, 0), A3=(0, 0)): self.k[1:] = [Cs_um, *xy(A1, 2), *xy(B2, 1), *xy(A2, 3), *xy(A3, 4)]
    def acquire(self):
        if self.n == 16: self.sec1 = time.time() - self.t
        q = self.p + self.k; q[0] = self.p[0] + self.scale * self.k[0]; x = sum(self.M.image(q + d * np.eye(10)[0], *self.s[self.n]) for d in self.z) / len(self.z); self.n += 1
        x = noisy(x.cpu().numpy(), self.kw.get("dose", 0), self.g); self.sig.append(np.sqrt(np.clip(x, 0, None))[self.m].var()); return type("Image", (), {"arrays": {"pattern": x}})
    def left(self): return self.p + self.k + self.M.thick / 20 * np.eye(10)[0]


if __name__ == "__main__":
    limit = "--limit" in sys.argv; args = [a for a in sys.argv[1:] if a != "--limit"]; film = args[0]; folder, kw = FILMS[film]; loaded = time.time() - BORN
    for c in map(int, args[1:]):
        S = Scope(f"{folder}/pot_{c}.npz", c, kw); start = err(S.left()); old = sub.second_round
        def hook(*a): S.after1 = S.left(); return old(*a)
        sub.second_round = hook; log = []
        if limit: sub.T0 = time.time() - loaded
        else: sub.BUDGET_S = 1e4; sub.T0 = time.time()
        t0 = sub.T0
        _, _, res = sub.corrector(S, log); sub.second_round = old; e2 = S.left(); e1 = S.after1 if S.after1 is not None else e2
        if limit: print(f"LIMIT|{film}|{c}|seconds used, libraries included: {time.time() - t0:.0f}")
        print(f"ROUND|{film}|{c}|{start:.0f}|{err(e1):.2f}|{res / np.mean(S.sig[:16]):.3f}|{err(e2):.2f}|{log[-1][1]:.3f}|{S.n}|{S.sec1:.0f}+{time.time() - S.t - S.sec1:.0f}|{np.round(e1, 2).tolist()}|{np.round(e2, 2).tolist()}|" + " ".join(f"{a if isinstance(a, str) else round(a, 2)}:{b:.2g}" for a, b in log), flush=True)
