"""Cache LOSO per-view predictions (soft fraction) for each ROI. One model per (view, kind), trained only on the 2 training specimens.
Also inner-fold predictions (train on 1 specimen, predict the other training specimen) so that policy/gate choices can be made without
touching the held-out specimen.  Output: c3p19/perview.json"""
import numpy as np, json, itertools, sys
sys.path.insert(0, "c3p19")
import seg
from reliable_sem.core import Dataset

VIEWS = ("bse_low", "bse_high", "se_low", "se_high"); KINDS = ("logreg", "gbm")

def fit_pred(train, test, D, view, kind):
    X, y = seg.sample(train, D, (view,)); m = seg.make_model(kind).fit(X, y)
    return {g["roi"]: float(seg.predict_frac(m, {view: D.image(g["roi"], view)}, (view,))[0]) for g in test}

if __name__ == "__main__":
    D = Dataset(seg.DATA); specs = sorted({r["specimen"] for r in D.regions}); by = {s: [r for r in D.regions if r["specimen"] == s] for s in specs}
    out = {"truth": {r["roi"]: float(D.label(r["roi"]).mean()) for r in D.regions}, "spec": {r["roi"]: r["specimen"] for r in D.regions},
           "outer": {}, "inner": {}}
    for held in specs:
        train = [r for s in specs if s != held for r in by[s]]
        for view, kind in itertools.product(VIEWS, KINDS):
            out["outer"].setdefault(f"{view}|{kind}", {}).update(fit_pred(train, by[held], D, view, kind))
        # inner: for outer-held specimen, train on one remaining specimen, predict the other remaining one
        rest = [s for s in specs if s != held]
        for a, b in (rest, rest[::-1]):
            for view, kind in itertools.product(VIEWS, KINDS):
                out["inner"].setdefault(held, {}).setdefault(f"{view}|{kind}", {}).update(fit_pred(by[a], by[b], D, view, kind))
        print("done", held, flush=True)
    json.dump(out, open("c3p19/perview.json", "w"), indent=1)
