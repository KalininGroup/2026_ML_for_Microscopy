import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import find_peaks
import qmc_gap as q
from cascade_hunters.io import load_theory
from scipy.ndimage import gaussian_filter1d
S=list(q.sets()); fig,ax=plt.subplots(1,3,figsize=(17,5))
for a,nu0 in zip(ax,(0.,-.15,.15)):
    for lab,d,n,w in S:
        if lab.startswith("IPT f ") : continue
        j=np.abs(n-nu0).argmin(); c=gaussian_filter1d(d[:,j],1.5/(w[1]-w[0])); k=np.abs(w)<=75; c,W=c[k]/c[k&True].max() if False else c[k],w[k]; c=c/c.max(); a.plot(W,c,label=f"{lab} nu={n[j]:.2f}")
        p,_=find_peaks(c,prominence=.04)
        if nu0==0: print(lab,"nu",round(float(n[j]),3),"peaks",[(round(float(W[i]),1),round(float(c[i]),2)) for i in p])
    a.legend(fontsize=6); a.set_title(str(nu0))
plt.tight_layout(); plt.savefig("results/linecut.png",dpi=70)
