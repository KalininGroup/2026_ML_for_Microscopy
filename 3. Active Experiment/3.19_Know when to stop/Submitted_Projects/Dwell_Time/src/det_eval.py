"""Round 3: does a cheap second-detector image rescue abstentions? (declared alternatives D1, D2)

Polarity and blur for each (detector, voltage) are fitted on training units: choose among {dark, bright} x SIG the
two-class fraction with the lowest training MAE; a bracket correction (beta) is fitted the same way as for BSE.
D1 (agreement): if the BSE acceptance test fails, acquire the cheap SE (else InLens) image at the same voltage
    (cost +1); accept the BSE estimate if |BSE - detector| <= TOL and the BSE estimate is plausible.
D2 (fusion):    same trigger; report the mean of the two estimates if they agree within TOL.
Detector preference order (SE first, InLens second) is fixed in advance; only one extra detector image is taken.
"""
import json, numpy as np, collections
from v3lib import *
import controller as C

DF = json.load(open("det_feats.json"))
DET_ORDER = ["SE", "InLens"]


def det_key(u, d):
    return f"{u['inst']}|{u['region']}|{u['voltage']}|{d}"


def fit_det(train):
    models = {}
    for d in DET_ORDER:
        for v in (5000, 10000, 20000):
            tr = [u for u in train if u["voltage"] == v and det_key(u, d) in DF]
            if len(tr) < 4:
                continue
            best = None
            for pol in ("dark", "bright"):
                for s in C.np.array([0.3, 0.45, 0.65, 1.0]):
                    s = float(s)
                    e = np.mean([abs(DF[det_key(u, d)][f"{pol}_{s}"] - u["ref"]) for u in tr])
                    if best is None or e < best[0]:
                        best = (e, pol, s)
            _, pol, s = best
            f2 = lambda u, pol=pol, s=s, d=d: DF[det_key(u, d)][f"{pol}_{s}"]
            f3 = lambda u, pol=pol, s=s, d=d: DF[det_key(u, d)][f"{pol}3_{s}"]
            w = np.array([f2(u) - f3(u) for u in tr]); e = np.array([f2(u) - u["ref"] for u in tr])
            beta = float(np.clip((w @ e) / (w @ w + 1e-12), 0, 1))
            models[(d, v)] = (lambda u, f2=f2, f3=f3, beta=beta: f2(u) - beta * (f2(u) - f3(u)), pol, s, best[0] * 100)
    return models


def rescue(u, E, m, D, mode):
    """Cheap BSE at the unit's own voltage; if rejected, one cheap second-detector image."""
    est = E["low_E1v"](u)
    if C.accept(u, "low", m["sigma_low"], est):
        return dict(est=est, cost=1, accepted=True, trace="bse>accept")
    for d in DET_ORDER:
        if (d, u["voltage"]) in D and det_key(u, d) in DF:
            ed = D[(d, u["voltage"])][0](u)
            agree = abs(ed - est) * 100 <= TOL and C.LO <= est <= C.HI
            out = est if mode == "D1" else 0.5 * (est + ed)
            return dict(est=out, cost=2, accepted=bool(agree), trace=f"bse>{d}>{'accept' if agree else 'abstain'}")
    return dict(est=est, cost=1, accepted=False, trace="bse>abstain")


def evaluate(folds, test_filter=lambda u: True):
    res = collections.defaultdict(list)
    for tr, te in folds:
        E, m = fit_estimators(tr); D = fit_det(tr)
        for u in te:
            if not test_filter(u):
                continue
            base = dict(est=E["low_E1v"](u), cost=1, accepted=C.accept(u, "low", m["sigma_low"], E["low_E1v"](u)), trace="bse")
            for name, r in [("BSE test only (round 2)", base), ("D1 agreement rescue", rescue(u, E, m, D, "D1")),
                            ("D2 fusion rescue", rescue(u, E, m, D, "D2"))]:
                res[name].append(dict(err=abs(r["est"] - u["ref"]) * 100, accepted=r["accepted"], specimen=u["specimen"],
                                      cost=r["cost"], trace=r["trace"], roi=u["roi"], kV=u["voltage"] // 1000))
    return res


if __name__ == "__main__":
    U = dev_units()
    print("detector images available:", len(DF))
    E_all, _ = fit_estimators(U); D_all = fit_det(U)
    print("polarity/blur chosen on ALL dev (reference only):", {f"{k[0]}@{k[1]//1000}": (v[1], v[2], round(v[3], 1)) for k, v in D_all.items()})
    for label, F, filt in [("DEV doubly held-out, all voltages", folds_double(U), lambda u: True),
                           ("DEV doubly held-out, 20 kV units", folds_double(U), lambda u: u["voltage"] == 20000),
                           ("DEV doubly held-out, 10 kV units", folds_double(U), lambda u: u["voltage"] == 10000)]:
        print(f"\n== {label}")
        res = evaluate(F, filt)
        for k, rows in res.items():
            print(fmt(outcomes(rows), k))
            if k != "BSE test only (round 2)":
                resc = [r for r in rows if ">accept" in r["trace"] and r["trace"] != "bse>accept"]
                print(f"      rescued {len(resc)}: correct {sum(r['err']<=5 for r in resc)}, wrong {sum(r['err']>5 for r in resc)}")
    ST = lambda u: u["inst"] == "Helios" and u["voltage"] == 10000
    print("\n== OFFICIAL 10 kV replay (specimen held out)")
    res = evaluate(folds_specimen(U, ST))
    for k, rows in res.items():
        print(fmt(outcomes(rows), k))
    json.dump(res, open("det_eval.json", "w"), indent=1)
