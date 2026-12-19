import numpy as np, json
from env import *
tem = tk.connect()
def stem(**kw):
    tem.set(mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5, convergence_mrad=22, dose=400, detector="haadf", **kw)
    return tem.acquire()
print("== HAADF vs thickness")
for t in [2, 5, 10, 20, 40, 80]:
    a = stem(thickness_nm=t); I = a.arrays["image"]; print(t, "mean %.4g max %.4g" % (I.mean(), I.max()))
print("== HAADF vs inner angle")
for din in [40, 70, 100, 150]:
    try:
        tem.set(mode="stem", specimen="sto", thickness_nm=15, detector="haadf", detector_mrad=[din, 200]); a = tem.acquire(); I=a.arrays["image"]; print(din, tem.state()["detector_mrad"], "mean %.4g max %.4g" % (I.mean(), I.max()))
    except Exception as e: print(din, "ERR", e)
print("== probe vs alpha")
lam = 0.025079
for al in [10, 15, 22, 30]:
    tem.set(mode="stem", specimen="sto", thickness_nm=15, convergence_mrad=al, detector="haadf", detector_mrad=[70,200]); a = tem.acquire(); p = a.arrays["probe"]; px = a.meta["calibration"].get("probe_pixel_A")
    c = np.array(np.unravel_index(np.argmax(p), p.shape)); prof = p[c[0]]; half = prof.max()/2; above = np.where(prof >= half)[0]
    # subpixel FWHM
    i0, i1 = above[0], above[-1]
    l = i0 - 1 + (half - prof[i0-1])/(prof[i0]-prof[i0-1]); r = i1 + (prof[i1]-half)/(prof[i1]-prof[i1+1])
    print(al, "probe shape", p.shape, "px", px, "FWHM %.3f A, Airy theory 0.514*lam/alpha = %.3f A" % ((r-l)*px, 0.514*lam/(al*1e-3)))
