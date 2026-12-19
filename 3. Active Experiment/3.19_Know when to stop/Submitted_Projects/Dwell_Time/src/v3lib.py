"""Shared machinery for round 2: units, folds, estimators, outcome accounting."""
import json
import numpy as np

TOL = 5.0
SIG = [0.3, 0.45, 0.65, 1.0]
DSK = ["ds_0.3_0.6", "ds_0.6_1.0"]


def load(split):
    U = json.load(open(f"v3_{split}.json"))
    for u in U:
        u["inst"] = u["sem"].split()[0] + ("G4" if "G4" in u["sem"] else "")
        u["ratio"] = u["cost"]["bse_high"] / u["cost"]["bse_low"]
    return U


def dev_units():
    return load("dev") + load("starter")


def folds_double(U):
    """(train, test) pairs holding out one specimen AND one instrument."""
    out = []
    for s in sorted({u["specimen"] for u in U}):
        for i in sorted({u["inst"] for u in U}):
            te = [u for u in U if u["specimen"] == s and u["inst"] == i]
            tr = [u for u in U if u["specimen"] != s and u["inst"] != i]
            if te:
                out.append((tr, te))
    return out


def folds_specimen(U, test_filter=lambda u: True):
    out = []
    for s in sorted({u["specimen"] for u in U}):
        te = [u for u in U if u["specimen"] == s and test_filter(u)]
        tr = [u for u in U if u["specimen"] != s]
        if te:
            out.append((tr, te))
    return out


# ------------------------------------------------------------------ estimators
def f2(u, v, s): return u[v][f"G{s}"]
def f3(u, v, s): return u[v][f"T3_{s}"]
def width(u, v, s): return f2(u, v, s) - f3(u, v, s)


def fit_estimators(train):
    """Returns dict of estimator functions (unit -> fraction) for low and high views, each fitted on train only."""
    def best_sigma(view):
        return min(SIG, key=lambda s: np.mean([abs(f2(u, view, s) - u["ref"]) for u in train]))
    sl, sh = best_sigma("low"), best_sigma("high")
    kd = min(DSK, key=lambda k: np.mean([abs(u["high"][k] - u["ref"]) for u in train]))

    def beta_fit(view, s, by_voltage):
        res = {}
        groups = [5000, 10000, 20000] if by_voltage else [None]
        for g in groups:
            tr = [u for u in train if g is None or u["voltage"] == g]
            w = np.array([width(u, view, s) for u in tr]); e = np.array([f2(u, view, s) - u["ref"] for u in tr])
            b = float(np.clip((w @ e) / (w @ w + 1e-12), 0, 1))   # fraction of the ambiguous band that is not carbide
            res[g] = b
        return res
    b_low, b_low_v = beta_fit("low", sl, False), beta_fit("low", sl, True)
    b_high = beta_fit("high", sh, False)
    E = {
        "low_E0": lambda u: f2(u, "low", sl),
        "low_E1": lambda u: f2(u, "low", sl) - b_low[None] * width(u, "low", sl),
        "low_E1v": lambda u: f2(u, "low", sl) - b_low_v[u["voltage"]] * width(u, "low", sl),
        "high_H0": lambda u: u["high"][kd],
        "high_H1": lambda u: f2(u, "high", sh) - b_high[None] * width(u, "high", sh),
    }
    meta = dict(sigma_low=sl, sigma_high=sh, kd=kd, beta_low=b_low[None], beta_low_v=b_low_v, beta_high=b_high[None])
    return E, meta


def outcomes(rows):
    """rows: dicts with err (pp), accepted (bool), specimen, cost. Returns the four-outcome summary."""
    n = len(rows)
    acc = [r for r in rows if r["accepted"]]
    ab = [r for r in rows if not r["accepted"]]
    ca = sum(r["err"] <= TOL for r in acc)
    ia = len(acc) - ca
    specs = sorted({r["specimen"] for r in rows})
    spec_mae = {s: float(np.mean([r["err"] for r in rows if r["specimen"] == s])) for s in specs}
    spec_acc = {s: [r["err"] for r in acc if r["specimen"] == s] for s in specs}
    return dict(n=n, correct_accept=ca, wrong_accept=ia, justified_abstain=sum(r["err"] > TOL for r in ab),
                unnecessary_abstain=sum(r["err"] <= TOL for r in ab),
                wrong_rate=(ia / len(acc)) if acc else float("nan"), correct_rate=ca / n, coverage=len(acc) / n,
                mae_all=float(np.mean(list(spec_mae.values()))),
                mae_acc=float(np.mean([np.mean(v) for v in spec_acc.values() if v])) if acc else float("nan"),
                worst_spec_mae=max(spec_mae.values()), cost=float(np.mean([r["cost"] for r in rows])))


def fmt(o, label):
    return (f"{label:40s} correct {o['correct_accept']:3d}/{o['n']:3d} ({o['correct_rate']*100:3.0f}%) | wrong {o['wrong_accept']:3d} "
            f"({o['wrong_rate']*100:4.1f}% of acc) | abst just {o['justified_abstain']:2d} unnec {o['unnecessary_abstain']:2d} | "
            f"MAE all {o['mae_all']:5.2f} acc {o['mae_acc']:5.2f} worst-spec {o['worst_spec_mae']:5.2f} | cost {o['cost']:5.1f}x")
