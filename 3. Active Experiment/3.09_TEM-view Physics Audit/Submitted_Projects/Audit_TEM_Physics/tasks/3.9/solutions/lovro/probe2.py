import numpy as np, json
from env import *
tem = tk.connect()
for spec in ["sto","au","si"]:
    out=[]
    for t in [2, 10, 40]:
        tem.set(mode="stem", specimen=spec, kV=200, corrector=True, fov_nm=5, convergence_mrad=22, detector="haadf", thickness_nm=t, camera_length_mm=1000)
        I = tem.acquire().arrays["image"]; out.append((t, round(float(I.mean()),5), round(float(I.max()),5), tem.state()["thickness_nm"]))
    print(spec, out)
print("== vs camera length (detector angles)")
for L in [300, 600, 1000, 2000, 4000]:
    tem.set(mode="stem", specimen="sto", thickness_nm=15, camera_length_mm=L)
    I = tem.acquire().arrays["image"]; print(L, tem.state()["detector_mrad"], round(float(I.mean()),5), round(float(I.max()),5))
print("== probe vs alpha")
lam = 0.025079
for al in [10, 15, 22, 30]:
    tem.set(mode="stem", specimen="sto", camera_length_mm=1000, convergence_mrad=al); a = tem.acquire(); p = a.arrays["probe"]; px = a.meta["calibration"].get("probe_pixel_A")
    c = np.array(np.unravel_index(np.argmax(p), p.shape)); prof = p[c[0]].astype(float); half = prof.max()/2; above = np.where(prof >= half)[0]
    i0, i1 = above[0], above[-1]
    l = i0 - 1 + (half - prof[i0-1])/(prof[i0]-prof[i0-1]); r = i1 + (prof[i1]-half)/(prof[i1]-prof[i1+1])
    print(al, p.shape, px, "FWHM %.3f A | Airy 0.514 lam/alpha = %.3f A" % ((r-l)*px, 0.514*lam/(al*1e-3)))
