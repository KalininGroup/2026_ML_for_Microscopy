import numpy as np, json
from scipy.optimize import minimize
from pipeline import Fitter, corr, focal_spread
from env import D
f = Fitter()
s = np.load(f"{D}/tem_focal_series.npz"); imgs, dfs = s["images"], s["defocus_nm_nominal"]
base = {**f.base, "corrector": False, "dE": 0.7, "magCal": 0.96873}
def chi2(sims):
    tot=0
    for sm, d in zip(sims, imgs):
        A = np.vstack([sm.ravel(), np.ones(sm.size)]).T
        coef,*_ = np.linalg.lstsq(A, d.ravel(), rcond=None); lam = np.clip(A@coef, 1e-3, None)
        tot += (((d.ravel()-lam)**2)/lam).sum()
    return tot
def cost(x, conv):
    cs, cc = x
    try: sims = f.tem_series({**base, "CsUnc": cs, "Cc": cc, "convTEM": conv}, dfs)
    except Exception: return 1e12
    return chi2(sims)
out=[]
x=[2.327, 1.62]
for conv in np.arange(0.07, 0.131, 0.005):
    r = minimize(cost, x, args=(conv,), method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-3, maxiter=300, initial_simplex=[x,[x[0]+0.02,x[1]],[x[0],x[1]+0.1]]))
    x = list(r.x); out.append((conv, r.x[0], r.x[1], focal_spread(r.x[1],0.7), r.fun)); print(np.round(out[-1],5), flush=True)
json.dump([list(map(float,o)) for o in out], open("profscan.json","w"))
