import numpy as np, json
from scipy.optimize import minimize
from env import *
tem = tk.connect()
dat = np.load(f"{D}/diffraction_au.npz")["pattern"]
base = {**tem.profile(), "corrector": False}
def sim(pr):
    tem.set_profile(pr); tem.set(mode="diff", specimen="au", kV=200, camera_length_mm=1000, dose=400)
    a = tem.acquire(); return a
a = sim(base); print(a.arrays.keys(), a.meta.get("calibration"), {k:v.shape for k,v in a.arrays.items()})
def corr(a,b): a=a-a.mean(); b=b-b.mean(); return (a*b).sum()/np.sqrt((a*a).sum()*(b*b).sum())
T = lambda x: np.log1p(np.clip(x,0,None))
print("data range", dat.min(), dat.max(), dat.mean())
P = a.arrays["pattern"]; print("sim range", P.min(), P.max(), P.mean())
def cost(x, v=False):
    c, e, ang = x
    if e < 0: e = -e; ang += 90
    try: P = sim({**base, "camLCal": c, "ellip": e, "ellipAng": ang}).arrays["pattern"]
    except Exception as ex: return 10
    r = corr(T(P), T(dat))
    if v: print(x, r)
    return -r
for c in np.arange(0.9,1.11,0.02): print(round(c,3), -cost([c,0,0]))
from scipy.ndimage import gaussian_filter
def prep(P):
    L = np.log1p(np.clip(P,0,None) * (200.0/ P.mean()))
    return L - gaussian_filter(L, 6)
Dp = prep(dat)
yy,xx = np.indices(dat.shape); rr = np.hypot(yy-128, xx-128); M = (rr>12)&(rr<126)
def cost2(x, v=False):
    c, e, ang = x
    e = abs(e)
    try: P = sim({**base, "camLCal": float(c), "ellip": float(e), "ellipAng": float(ang)}).arrays["pattern"]
    except Exception as ex: return 10
    r = corr(prep(P)[M], Dp[M])
    if v: print(np.round(x,5), r)
    return -r
for c in np.arange(1.0,1.08,0.01): print(round(c,3), -cost2([c,0,0]))
best=None
for c0 in [1.03,1.04,1.05]:
  for a0 in [-60,0,60]:
    r = minimize(cost2, [c0, 0.01, a0], method="Nelder-Mead", options=dict(xatol=1e-5,fatol=1e-7,maxiter=400, initial_simplex=[[c0,0.01,a0],[c0+0.01,0.01,a0],[c0,0.02,a0],[c0,0.01,a0+30]]))
    print(c0,a0,r.x,r.fun)
    if best is None or r.fun<best.fun: best=r
cost2(best.x, True)
json.dump({"x":list(best.x),"fun":best.fun}, open("diff_fit.json","w"))
