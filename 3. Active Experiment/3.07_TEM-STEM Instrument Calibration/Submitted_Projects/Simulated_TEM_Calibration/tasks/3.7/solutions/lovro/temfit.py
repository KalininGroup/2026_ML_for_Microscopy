import numpy as np, json, sys
from scipy.optimize import minimize
from env import *
tem = tk.connect()
s = np.load(f"{D}/tem_focal_series.npz"); imgs = s["images"]; dfs = s["defocus_nm_nominal"]
base = {**tem.profile(), "corrector": False}
def sim(pr, df):
    tem.set_profile(pr); tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400, defocus_nm=float(df))
    return tem.acquire().arrays["image"]
def corr(a,b): a=a-a.mean(); b=b-b.mean(); return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
def cost(x, verbose=False):
    m, cs, cc, conv = x
    try:
        pr = {**base, "magCal": m, "CsUnc": cs, "Cc": cc, "convTEM": conv}
        r = [corr(sim(pr, df), im) for df, im in zip(dfs, imgs)]
    except Exception as e:
        return 10.0
    if verbose: print(np.round(x,5), np.round(r,4))
    return -np.mean(r)
# coarse magCal scan
best=None
for m in np.arange(0.955,0.985,0.0025):
    c=cost([m,1.2,1.2,0.08])
    if best is None or c<best[0]: best=(c,m)
print("coarse mag", best)
# coarse Cs scan
bc=None
for cs in np.arange(0.8,2.81,0.2):
    c=cost([best[1],cs,1.2,0.08])
    if bc is None or c<bc[0]: bc=(c,cs)
print("coarse cs", bc)
x0=[best[1], bc[1], 1.8, 0.09]
res = minimize(cost, x0, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-7, maxiter=600, initial_simplex=None))
print(res.x, res.fun); cost(res.x, True)
json.dump({"x": list(res.x), "fun": res.fun}, open("tem_fit.json","w"))
