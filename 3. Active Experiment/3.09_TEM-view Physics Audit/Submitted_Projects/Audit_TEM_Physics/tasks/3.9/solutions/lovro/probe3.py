import numpy as np, json
from env import *
tem = tk.connect()
print("== diffraction vs temperature (Debye-Waller)")
pats = {}
for holder, T in [("room", 293), ("ln2", 95), ("heating", 900)]:
    try:
        tem.set(mode="diff", specimen="au", kV=200, camera_length_mm=1000, holder=holder, temperature_K=T)
        P = tem.acquire().arrays["pattern"]; pats[T] = P; print(holder, tem.state()["temperature_K"], P.sum(), P.max())
    except Exception as e: print(holder, "ERR", e)
ks = sorted(pats)
for T in ks:
    P = pats[T]; yy, xx = np.indices(P.shape); r = np.hypot(yy-128, xx-128)
    print(T, "outer-ring (r>60px) fraction %.4g" % (P[r>60].sum()/P[r>8].sum()))
print("== shot noise (realistic=True) in TEM")
tem.set(holder="room", temperature_K=293)
for dose in [10, 100, 1000]:
    tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, defocus_nm=-100, dose=dose, realistic=True)
    a = tem.acquire().arrays["image"]; b = tem.acquire().arrays["image"]
    d = (a.astype(float)-b)/np.sqrt(2)
    print(dose, "mean %.4g var(diff) %.4g ratio var/mean %.3f" % (a.mean(), d.var(), d.var()/a.mean()), "dtype", a.dtype, "min", a.min())
tem.set(realistic=False)
