import numpy as np, json
from scipy.optimize import minimize
from env import *
tem = tk.connect()
dat = np.load(f"{D}/stem_haadf_sto.npz")["image"]
base = {**tem.profile(), "corrector": True}
def sim(pr):
    tem.set_profile(pr); tem.set(mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5, convergence_mrad=22, dose=400, detector="haadf")
    return tem.acquire()
a = sim(base); print(a.arrays.keys(), a.meta.get("calibration")); print(tem.state())
def corr(a,b): a=a-a.mean(); b=b-b.mean(); return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
print("corr default", corr(a.arrays["image"], dat), dat.mean(), dat.std())
def cost(x, v=False):
    m, ss, asp, sh = x
    try: I = sim({**base, "magCal": float(m), "sourceSize": float(ss), "scanAspect": float(asp), "scanShear": float(sh)}).arrays["image"]
    except Exception as e: return 10
    r = corr(I, dat)
    if v: print(np.round(x,5), r)
    return -r
for m in np.arange(0.95,1.0,0.005): print(round(m,4), -cost([m,0.7,1,0]))
base["camLCal"] = 1.04704; base["ellip"]=0.03381; base["ellipAng"]=24.085
best=None
for x0 in [[0.97,0.7,1.0,0.0],[0.97,1.0,0.98,1.0],[0.99,0.5,1.02,-1.0],[0.97,1.2,1.0,-2]]:
    simp=[x0]+[list(np.array(x0)+np.eye(4)[i]*[0.01,0.2,0.01,0.8][i]) for i in range(4)]
    r=minimize(cost,x0,method="Nelder-Mead",options=dict(xatol=1e-6,fatol=1e-8,maxiter=800,initial_simplex=simp))
    print(x0, np.round(r.x,5), r.fun)
    if best is None or r.fun<best.fun: best=r
cost(best.x, True)
json.dump({"x":list(best.x),"fun":best.fun}, open("stem_fit.json","w"))
