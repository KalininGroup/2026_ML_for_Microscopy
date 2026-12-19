"""Exploratory: as "two" of single_round_test.py, but focus and twofold astigmatism of the microscope drift by RATE nm per minute each (Kimoto and Ishizuka 2017: about 1), in a straight line, direction of the
astigmatism and sign at random. Clock, our assumption: 2 s per image, 240 s to calculate round 1, 20 s for round 2. The error is read when the knobs are set. The network's stored answer is the one without drift.
python optics_drift_test.py FILM CASE RATE
DRIFT | film | case | rate | at the start | after round 1 | at the end | unexplained in round 2 | errors of the ten, round 1 | at the end"""
import math, os, sys, time
import numpy as np
import single_round_test as C, second_round_test as T, submission as sub
PER_IMAGE, CALC1, CALC2 = 2., 240., 20.


class Scope(C.Scope):
    clock = 0.
    def drift(self):
        g = np.random.default_rng(19000 + self.case); a = g.random() * 2 * math.pi; d = np.zeros(10); d[0] = np.sign(g.random() - .5); d[2:4] = math.cos(a), math.sin(a); return d * self.rate * self.clock / 60
    def acquire(self):
        p = self.p; self.p = p + self.drift(); x = super().acquire(); self.p = p; self.clock += PER_IMAGE; return x
    def left(self): return super().left() + self.drift()


film, c, rate = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); folder, kw = T.FILMS[film]; 
if not sub.WEIGHTS.exists(): C.stored_network(f"{film} {c} 1")
S = Scope(f"{os.environ.get('POT', '.')}/{folder.split('/')[-1]}/pot_{c}.npz", c, kw, 1., False); S.case, S.rate = c, rate; start = T.err(S.left()); old = sub.second_round
def hook(*a): S.clock += CALC1; S.e1 = S.left(); return old(*a)
sub.second_round = hook; sub.BUDGET_S = 1e5; sub.T0 = time.time(); log = []; sub.corrector(S, log); S.clock += CALC2; e2 = S.left()
print(f"DRIFT|{film}|{c}|{rate:g}|{start:.0f}|{T.err(S.e1):.2f}|{T.err(e2):.2f}|{log[-1][1]:.3f}|{np.round(S.e1, 2).tolist()}|{np.round(e2, 2).tolist()}", flush=True)
