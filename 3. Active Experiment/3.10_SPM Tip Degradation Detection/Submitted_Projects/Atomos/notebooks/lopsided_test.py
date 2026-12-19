"""T5 lopsidedness test (merged double-tip copies, debris) for damage_notes.md.
Usage: python notebooks/lopsided_test.py scan_train_070 scan_train_010
Averages trace and retrace (parachuting cancels), measures |left-right| width
asymmetry 30% below the top of strong peaks; prints median z after onset+50. NumPy only.
"""
import numpy as np, sys
from pathlib import Path
C=Path('cache/rows')
def asym_line(z,P):
    s=np.convolve(z,np.ones(3)/3,'same'); n=s.size
    i=np.where((s[1:-1]>s[:-2])&(s[1:-1]>=s[2:]))[0]+1
    out=[]
    for k in i:
        h=s[k]; L=np.where(s[:k]>h)[0]; R=np.where(s[k+1:]>h)[0]
        l0=L[-1] if L.size else 0; r0=k+1+R[0] if R.size else n-1
        prom=h-max(s[l0:k+1].min(), s[k:r0+1].min())
        if prom<P: continue
        half=h-0.3*prom
        lb=np.where(s[:k]<half)[0]; rb=np.where(s[k+1:]<half)[0]
        if not lb.size or not rb.size: continue
        wl=k-lb[-1]; wr=rb[0]+1
        out.append(((wl-wr)/(wl+wr),prom))
    return out
for sid in sys.argv[1:]:
    d=np.load(C/f'{sid}.npz'); t=d['trace'].astype(float); r=d['retrace'].astype(float)
    cls,on,pix=int(d['degradation_class']),int(d['onset_line']),float(d['pixel_size_nm'])
    zt=t-np.median(t,1,keepdims=True); zr=r-np.median(r,1,keepdims=True)
    noise=1.4826*np.median(np.abs(np.diff(zt[:97],axis=1)))/np.sqrt(2); P=max(5*noise,0.3)
    W=8 if pix==1 else 4
    lines=list(range(0,97))+list(range(100,1024,3))
    zm=(zt+zr)/2
    At={y:[(abs(a),p) for a,p in asym_line(zm[y],P)] for y in lines}; Ar=At
    allp=[p for y in lines if y<97 for a,p in At[y]]
    Pbig=max(3*P,0.3*np.percentile(allp,95)) if allp else 3*P
    ys=[];tip=[];par=[]
    for y in lines:
        if y<W: continue
        pt=[a for yy in lines if y-W<yy<=y for a in At[yy] if a[1]>=Pbig]; pr=[a for yy in lines if y-W<yy<=y for a in Ar[yy] if a[1]>=Pbig]
        if len(pt)>=2 and len(pr)>=2:
            wm=lambda L: float(np.sum([a*p for a,p in L])/np.sum([p for a,p in L]))
            mt,mr=wm(pt),wm(pr); ys.append(y); tip.append(abs((mt+mr)/2)); par.append((mt-mr)/2)
    ys=np.array(ys); tip=np.array(tip); par=np.array(par)
    b=tip[ys<97]
    if b.size<10: print(f"{sid} c{cls}: too few peaks in lines 0-96"); continue
    med=np.median(b); mad=max(1.4826*np.median(np.abs(b-med)),0.02)
    z=(tip-med)/mad
    sel=ys>=on+50 if on>=0 else ys>=200
    extra=f" p99|z| {np.percentile(np.abs(z[sel]),99):5.1f}" if on<0 else ""
    print(f"{sid} c{cls} {pix:.0f}nm on{on:4d} | tip-lopsided base {med:+.3f} after {np.median(tip[sel]):+.3f}  median z {np.median(z[sel]):+6.1f}{extra} | parachute part base {np.median(par[ys<97]):+.3f} after {np.median(par[sel]):+.3f}",flush=True)
