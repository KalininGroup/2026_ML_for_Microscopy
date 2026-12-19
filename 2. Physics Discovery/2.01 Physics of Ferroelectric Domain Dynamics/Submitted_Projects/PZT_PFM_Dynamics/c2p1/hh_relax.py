import numpy as np, pandas as pd
from scipy.ndimage import median_filter, binary_opening, binary_closing, gaussian_filter, label
from skimage.measure import find_contours
from scipy.optimize import curve_fit
M=pd.read_csv("2_1/output/pfm_series_metadata.csv"); g=M[M.series=="HH"].sort_values("frame"); V=g.TipVoltage.values.astype(float); t=g.t_meas_s.values.astype(float); n=len(V)
ph=np.load("cache/pfm_HH.npz")["phase"]; px=10000/250.
def clean(i):
    m=median_filter((ph[i]<90).astype(np.uint8),7).astype(bool); m=binary_closing(binary_opening(m,iterations=2),iterations=2)
    lab,k=label(m); 
    for j in range(1,k+1):
        if (lab==j).sum()<150: m[lab==j]=False
    return m
dom=np.stack([clean(i) for i in range(n)])
A=dom.sum((1,2))*px**2/1e6
def plen(m): 
    c=find_contours(gaussian_filter(m.astype(float),1.5),0.5); return sum(np.hypot(*np.diff(x,axis=0).T).sum() for x in c)*px/1000
Pm=np.array([plen(m) for m in dom])
print("cleaned: area %.2f -> %.2f um2 ; wall length %.1f -> %.1f um"%(A[0],A[-1],Pm[0],Pm[-1]))
dA=-(np.diff(A)); dt=np.diff(t); pbar=0.5*(Pm[1:]+Pm[:-1]); dx=dA/pbar*1000   # nm of mean wall displacement per frame
v=dx/dt
Vt=V[1:]; Vmax=np.maximum.accumulate(V)[1:]; up=np.diff(V)>0
print("mean wall displacement per frame %.1f nm (std %.1f); wall speed %.3f nm/s; total mean displacement %.0f nm in %.0f min"%(dx.mean(),dx.std(),v.mean(),dx.sum(),t[-1]/60))
for nm,x in (("instantaneous V",Vt),("running-max V",Vmax),("frame index (time)",np.arange(len(Vt))*1.0),("dV (step)",np.diff(V))):
    print("   corr(dx, %s) = %.2f"%(nm,np.corrcoef(dx,x)[0,1]))
print("   steps with dx>0: %d/%d ; on bias-decrease steps mean dx %.1f nm (n=%d), on bias-increase %.1f nm (n=%d)"%((dx>0).sum(),len(dx),dx[~up].mean(),(~up).sum(),dx[up].mean(),up.sum()))
f=lambda tt,Ainf,A0,tau,b: Ainf+(A0-Ainf)*np.exp(-(tt/tau)**b)
try:
    p,_=curve_fit(f,t,A,p0=[5,A[0],5000,1],bounds=([0,0,100,0.3],[40,40,1e6,3])); res=A-f(t,*p)
    print("stretched-exponential relaxation A(t): A_inf %.1f um2, tau %.0f s (%.0f min), beta %.2f ; rms residual %.2f um2"%(p[0],p[2],p[2]/60,p[3],res.std()))
    q=np.polyfit(t,A,1); print("   linear fit rms residual %.2f um2 (rate %.4f um2/min)"%(np.std(A-np.polyval(q,t)),q[0]*60))
except Exception as e: print("fit failed",e)
# bias dependence of the final state: A vs V (hysteresis check: same V at different times)
for vv in (3.0,3.5,4.0,5.0,5.5,6.5,7.5,8.0,8.5,9.0,9.5,10.0):
    idx=np.nonzero(np.isclose(V,vv))[0]
    if len(idx)>1: print("  V=%.1f visited at frames %s: area %s um2"%(vv,list(idx),np.round(A[idx],1)))
