"""Control for the second round: the same films and misalignments, but all 32 images in ONE round, before anything is corrected. submission.py is not changed, only its list of focus steps.
python single_round_test.py VARIANT FILM CASE [SCALE]      (films in pot and potB, made with make_potentials.py)
two     the version with two rounds, 16 + 16 images (second_round_test.py), run again
dense   one round, 32 different focus steps: the 16 published ones and 16 between them
near    one round, the same 32 focus steps as "two": the 16 published ones, then the 16 near ones of the second round
repeat  one round, the 16 published focus steps, twice
SCALE: true focus steps / set ones (only with "two").
CONTROL | variant | film | case | scale | start | after round 1 | unexplained | at the end | unexplained | images | seconds | errors of the ten, round 1 | at the end"""
import json, math, os, sys, time
import numpy as np, torch
import submission as sub
import second_round_test as T
from robust_submission import shifts
EXTRA, NEAR = sub.EXTRA, sub.NEAR
MORE = {"two": (), "repeat": sub.OFFS + EXTRA, "near": tuple(-o for o in NEAR[::-1]) + NEAR,
        "dense": (-350, -275, -225, -175, -125, -75, -37, -12, 12, 37, 75, 125, 175, 225, 275, 325)}


class Scope(T.Scope):
    """The film goes on moving in the same direction during images 17 to 32 of a single round."""
    def __init__(self, pot, c, kw, scale, one):
        super().__init__(pot, c, kw, scale)
        if one and kw.get("drift"):
            g = np.random.default_rng(8000 + c); a = g.random(2)[0] * 2 * math.pi; first = kw["drift"] * (np.arange(32) - 7.5)[:, None] * [math.cos(a), math.sin(a)]
            first[:16] = self.s[:16]; first[16:] += .2 * kw["drift"] * np.random.default_rng(18000 + c).normal(size=(16, 2)); self.s = first
    def left(self): return self.p + self.k * np.r_[self.scale, np.ones(9)] + self.M.thick / 20 * np.eye(10)[0]


def stored_network(key):
    """The network's answer to the first 8 images (the same in all variants), computed beforehand, for a computer without the weights (key: "film case scale")."""
    import model
    out = torch.tensor(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "network_table.json")))[key])
    class Net:
        def __init__(self, n): self.dev = "cpu"
        def to(self, dev): self.dev = dev; return self
        def eval(self): return self
        def load_state_dict(self, d): pass
        def __call__(self, x): return out.to(self.dev)[None], None
    model.Net = Net; sub.weights_problem = lambda: ""; torch.load = lambda *a, **k: {"net": None}


def run(variant, film, c, scale=1., table=True):
    folder, kw = T.FILMS[film]; folder = os.environ.get("POT", ".") + "/" + folder.split("/")[-1]; one = variant != "two"
    if table and not sub.WEIGHTS.exists(): stored_network(f"{film} {c} {scale:g}")
    sub.EXTRA = EXTRA + MORE[variant]; sub.WINDOWS = (2, 4, 8, 16) if one else (2, 4, 8)      # the movement is measured on 4, 8, 16 and then all 32 images
    S = Scope(f"{folder}/pot_{c}.npz", c, kw, scale, one); start = T.err(S.left()); old = sub.second_round; n1 = []
    def hook(tem, solver, best, end, log): S.after1 = S.left(); n1.append(S.n); return best if one else old(tem, solver, best, end, log)
    sub.second_round = hook; sub.BUDGET_S = 1e5; sub.T0 = time.time(); log = []; _, _, res = sub.corrector(S, log); sub.second_round = old
    e2 = S.left(); e1 = S.after1; r1 = res / np.mean(S.sig[:n1[0]]); r2 = r1 if one else log[-1][1]
    print(f"CONTROL|{variant}|{film}|{c}|{scale:g}|{start:.0f}|{T.err(e1):.2f}|{r1:.3f}|{T.err(e2):.2f}|{r2:.3f}|{S.n}|{time.time() - S.t:.0f}|{np.round(e1, 2).tolist()}|{np.round(e2, 2).tolist()}|"
          + " ".join(f"{a if isinstance(a, str) else round(a, 2)}:{b:.2g}" for a, b in log), flush=True)


if __name__ == "__main__": run(sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else 1.)
