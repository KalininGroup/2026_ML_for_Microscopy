import sys, numpy as np, temview_kit as tk, itertools
sys.path.insert(0, "c3_analysis")   # run from repo root
import diff_baseline as B
tem = tk.connect()
A={"au":4.078,"si":5.431}
def allowed(sp,h,k,l):
    p=lambda *x: all(v%2==0 for v in x) or all(v%2==1 for v in x)
    if sp=="au": return p(h,k,l)
    ok=p(h,k,l)
    if not ok: return False
    if all(v%2==0 for v in (h,k,l)): return (h+k+l)%4==0
    return True
for sp,z in (("au",[0,0,1]),("si",[0,0,1]),("si",[0,1,1])):
    tem.set(mode="diff", specimen=sp, kV=200, camera_length_mm=800, dose=1e6, zone_axis=z)
    acq=tem.acquire(); img=np.asarray(acq["pattern"],float); k=float(acq.calibration["k_per_px_invA"])
    spots=B.spots(img); g=np.hypot(spots[:,0],spots[:,1])*k
    ints=[]
    out=[]
    for sx,gg in zip(spots,g):
        # nearest hkl in zone by |g| only
        best=None
        for h,kk,l in itertools.product(range(-6,7),repeat=3):
            if (h,kk,l)==(0,0,0) or h*z[0]+kk*z[1]+l*z[2]!=0: continue
            d=abs(np.sqrt(h*h+kk*kk+l*l)/A[sp]-gg)
            if best is None or d<best[0]: best=(d,(h,kk,l))
        out.append((round(gg,3),best[1],allowed(sp,*best[1]),round(best[0],3)))
    out=sorted(set((o[0],o[1],o[2]) for o in out))[:14]
    nf=sum(1 for o in out if not o[2])
    print(sp,z,"n spots",len(spots),"| forbidden-assigned",nf); [print("  ",o) for o in out]
