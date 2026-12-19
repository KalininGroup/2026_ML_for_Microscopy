import sys, numpy as np, temview_kit as tk
sys.path.insert(0, "c3_analysis")   # run from repo root
import diff_baseline as B
tem = tk.connect()
tem.set(mode="diff", specimen="au", kV=200, camera_length_mm=800, dose=1e6, zone_axis=[0,0,1], thickness_nm=5)
acq=tem.acquire(); img=np.asarray(acq["pattern"],float); k=float(acq.calibration["k_per_px_invA"])
sp=B.spots(img); print(sp.shape, sp[:3])
n=img.shape[0]; c=np.array([n/2,n/2])
# peak intensity (3x3 max) at each detected spot grouped by |g|
from collections import defaultdict
grp=defaultdict(list)
for row in sp:
    x,y=row[0],row[1]; g=np.hypot(x,y)*k
    X=int(round(x+n/2)); Y=int(round(y+n/2))
    grp[round(g,2)].append(img[max(Y-1,0):Y+2,max(X-1,0):X+2].max())
for g in sorted(grp): print(g, "n",len(grp[g]),"mean peak %.3g"%np.mean(grp[g]))
print("centre", img[n//2-1:n//2+2,n//2-1:n//2+2].max(), "img shape", img.shape)
