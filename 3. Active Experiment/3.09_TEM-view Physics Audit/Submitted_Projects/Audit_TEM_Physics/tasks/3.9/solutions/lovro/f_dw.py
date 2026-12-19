import numpy as np, json
from scipy.integrate import quad
from env import *
tem = tk.connect()
# Debye model B(T) for Au (Theta_D = 165 K, M = 196.97 u)
h=6.62607015e-34; kB=1.380649e-23; u=1.66053907e-27
def B_debye(T, Th=165.0, M=196.97):
    x = Th/T; phi = quad(lambda t: t/(np.exp(t)-1), 0, x)[0]/x
    return 6*h*h*T/(M*u*kB*Th*Th)*(phi + x/4)*1e20  # Å^2
a=4.0782; rings=[(1,1,1),(2,0,0),(2,2,0),(3,1,1),(2,2,2),(4,0,0),(3,3,1),(4,2,0),(4,2,2)]
pats={}
for holder,T in [("ln2",90),("room",293)]:
    tem.set(mode="diff", specimen="au", kV=200, camera_length_mm=1000, holder=holder, temperature_K=T, dose=400)
    a_=tem.acquire(); pats[tem.state()["temperature_K"]]=a_.arrays["pattern"].astype(float); kpp=a_.meta["calibration"]["k_per_px_invA"]
yy,xx=np.indices((256,256)); r=np.hypot(yy-127.5,xx-127.5)*kpp
rows=[]
Ts=sorted(pats)
for hkl in rings:
    g=np.sqrt(sum(i*i for i in hkl))/a; s=g/2
    m=(np.abs(r-g)<0.012)
    if g>r.max()*0.98: continue
    I={T:pats[T][m].sum() for T in Ts}
    twin=I[Ts[0]]/I[Ts[1]]
    exp_=np.exp(-2*(B_debye(Ts[0])-B_debye(Ts[1]))*s*s)
    rows.append(dict(hkl="".join(map(str,hkl)), g=round(g,3), twin_ratio_cold_over_room=round(twin,4), debye_waller_expected=round(exp_,4)))
    print(rows[-1])
print("B_Au(T):", {T: round(B_debye(T),3) for T in Ts}, "twin uses fixed B = 0.4 A^2")
json.dump(dict(T=Ts, rows=rows, B={str(T): B_debye(T) for T in Ts}), open("f_dw.json","w"), indent=1)
print("== dose / realistic independence")
res=[]
for real in (False, True):
    for dose in (1, 40, 400, 4000):
        tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, defocus_nm=-100, dose=dose, realistic=real, holder="room")
        I=tem.acquire().arrays["image"]; res.append((real,dose,float(I.mean()),float(I.std()),float(np.abs(I-tem.acquire().arrays["image"]).max())))
        print(res[-1])
json.dump(res, open("f_dose.json","w"))
try:
    tem.set(holder="heating")
except Exception as e: print("holder='heating' ->", e)
