import numpy as np
from sklearn.metrics import roc_auc_score
from v3lib import *
from risk import Risk, choose_alpha
U = dev_units()
def run(scheme_folds, est_name, which, view="low"):
    rows = []; aucs_y=[]; aucs_r=[]
    for tr, te in scheme_folds:
        E, meta = fit_estimators(tr); est = E[est_name]; s = meta["sigma_low" if view=="low" else "sigma_high"]
        def make(sub):
            E2, m2 = fit_estimators(sub); e2 = E2[est_name]
            return Risk(which, view).fit(sub, e2, m2["sigma_low" if view=="low" else "sigma_high"]), e2
        rk = Risk(which, view).fit(tr, est, s); alpha = choose_alpha(tr, make, None)
        r = rk.predict(te)
        for u, ri in zip(te, r):
            err = abs(est(u) - u["ref"]) * 100
            rows.append(dict(err=err, accepted=ri <= alpha, specimen=u["specimen"], cost=1.0, risk=ri, kV=u["voltage"]//1000))
    y = np.array([r["err"] > 5 for r in rows]); rr = np.array([r["risk"] for r in rows])
    auc = roc_auc_score(y, rr) if 0 < y.mean() < 1 else float("nan")
    return rows, auc
for scheme, F in [("DOUBLY held-out", folds_double(U)), ("specimen held-out", folds_specimen(U))]:
    print("==", scheme)
    for est in ["low_E0", "low_E1v"]:
        for which in ["R1", "R2"]:
            rows, auc = run(F, est, which)
            print(fmt(outcomes(rows), f"{est}+{which} (AUC {auc:.2f})"))
