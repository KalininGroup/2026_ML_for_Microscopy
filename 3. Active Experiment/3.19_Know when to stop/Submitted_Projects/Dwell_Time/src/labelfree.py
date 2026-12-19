"""Label-free acceptance rules with constants fixed by the tolerance (declared before evaluation).
Rule A: accept iff bracket width <= 2*TOL (10 pp).   Rule B: Rule A and D2 >= 2."""
import numpy as np
from v3lib import *
U = dev_units()
RULES = {"accept all": lambda u, s, v: True,
         "A: width<=10": lambda u, s, v: width(u, v, s) * 100 <= 10,
         "B: width<=10 & D2>=2": lambda u, s, v: width(u, v, s) * 100 <= 10 and u[v][f"D2_{s}"] >= 2}
def evaluate(F, est_name, view="low", rules=RULES):
    out = {}
    for tr, te in F:
        E, m = fit_estimators(tr); est = E[est_name]; s = m["sigma_low" if view == "low" else "sigma_high"]
        for rn, rule in rules.items():
            for u in te:
                out.setdefault(rn, []).append(dict(err=abs(est(u) - u["ref"]) * 100, accepted=bool(rule(u, s, view)),
                                                   specimen=u["specimen"], cost=1.0 if view == "low" else 1 + u["ratio"], kV=u["voltage"] // 1000, inst=u["inst"]))
    return out
if __name__ == "__main__":
    for scheme, F in [("DOUBLY held-out", folds_double(U))]:
        for est, view in [("low_E0", "low"), ("low_E1v", "low"), ("high_H0", "high"), ("high_H1", "high")]:
            print(f"== {scheme} | estimator {est}")
            for rn, rows in evaluate(F, est, view).items():
                print(fmt(outcomes(rows), rn))
                if rn != "accept all":
                    print("      by kV coverage/wrong:", {v: (round(np.mean([r['accepted'] for r in rows if r['kV']==v]),2),
                          sum(r['accepted'] and r['err']>5 for r in rows if r['kV']==v)) for v in (5,10,20)})
