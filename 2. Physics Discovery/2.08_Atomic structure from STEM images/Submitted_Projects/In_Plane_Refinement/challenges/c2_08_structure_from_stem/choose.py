"""Choice among the arrangements that solve.py fitted to the image, learned on the training crystals solved without themselves (loo.py). python choose.py = check on validation;
python choose.py val|test = writes the chosen answers for transfer.py and final.py"""
import json, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from solve import ROOT


def options(p): return [{k: v for k, v in p.items() if k != "others"}] + p["others"]


def rows(p):
    """Image misfit, chemistry, cell area and displacement of each option, alone and against the best of the crystal."""
    c = options(p); q = np.array([[np.log(o["chi"]), o["chem"], o["area"], o["moved"], o["pre"], len(o["el"])] for o in c], float); m = q.min(0); n = len(c)
    same = np.array([[o["el"] == u["el"] and abs(o["chi"] - u["chi"]) < .02 * u["chi"] for o in c] for u in c]).mean(1)
    best = q[q[:, 0].argmin()]; kind = q[q[:, 1].argmin()]
    return np.column_stack([q, q - m, q[:, 1] - best[1], q[:, 0] - kind[0], np.argsort(np.argsort(q[:, 1])), same, np.full(n, n), np.arange(n)])


val = lambda o: 1. if o["score"] is None or o["score"]["rmsA"] is None else min(1., o["score"]["rmsA"])


class Choice:
    def __init__(self, L):
        L = [p for _, p, *_ in L if p]; X = np.concatenate([rows(p) for p in L]); y = np.array([val(o) for p in L for o in options(p)]); w = np.concatenate([np.full(len(options(p)), len(options(p)) ** -.5) for p in L])
        self.m = [HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, min_samples_leaf=40, l2_regularization=1., max_features=.6, random_state=k).fit(X, y, sample_weight=w) for k in range(4)]
    def predicted(self, p): X = rows(p); return np.mean([m.predict(X) for m in self.m], 0)
    def __call__(self, p): s = self.predicted(p); c = options(p); k = int(s.argmin()); return c[k if s[k] < s[0] - .02 else 0]


SOURCE = dict(val="solve_val_L", test="solve_test")


def apply(what):
    ch = Choice(json.load(open(ROOT / "outputs/2.08/solve_loo.json"))); out = []
    for i, p, e, t, s in json.load(open(ROOT / f"outputs/2.08/{SOURCE[what]}.json")):
        if p: p["score"] = s; q = ch(p); p, s = {k: v for k, v in q.items() if k != "score"}, q.get("score")   # test answers carry no score: only export.py looks at the truth
        out.append((i, p, e, t, s))
    json.dump(out, open(ROOT / f"outputs/2.08/chosen_{what}.json", "w"))


if __name__ == "__main__" and len(sys.argv) > 1: apply(sys.argv[1])
elif __name__ == "__main__":
    L = json.load(open(ROOT / "outputs/2.08/solve_loo.json")); V = json.load(open(ROOT / "outputs/2.08/solve_val_L.json")); a = np.array([val(o) for _, p, *_ in L if p for o in options(p)[:1]]); print("training crystals solved without themselves", len(L), "mean (1 = wrong) %.3f" % a.mean())
    for _, p, e, t, s in V:
        if p: p["score"] = s
    ch = Choice(L); P = [p for _, p, *_ in V if p]
    for h, nm in ((slice(0, 175), "first half"), (slice(175, None), "second half"), (slice(None), "all")):
        r0, r1, r2 = (np.array([f(p) for p in P[h]]) for f in (lambda p: val(options(p)[0]), lambda p: val(ch(p)), lambda p: min(map(val, options(p))))); print(nm, "| now %.3f wrong %d | learned %.3f wrong %d | best possible %.3f wrong %d" % (r0.mean(), (r0 > .5).sum(), r1.mean(), (r1 > .5).sum(), r2.mean(), (r2 > .5).sum()), "| changed", sum(ch(p) is not None and ch(p)["ref"] != p["ref"] for p in P[h]))
    for p in P:
        q = ch(p)
        if q["ref"] != p["ref"]: print("".join(sorted(q["el"])), p["ref"][:14], "%.2f" % val(p), "->", q["ref"][:14], "%.2f" % val(q))
