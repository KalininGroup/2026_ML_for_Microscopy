"""Ghost score test (T4, copy-count version) for damage_notes.md.
Usage: python notebooks/ghost_copy_test.py scan_train_097 scan_train_010
Counts offsets between pairs of 2D peaks (5-45 nm apart), lines 0-96 vs a recent window;
prints the ghost score and the offset where copies are over-represented. NumPy only.
"""
import numpy as np, sys
from pathlib import Path
C=Path('cache/rows')
def maxf(a,k):
    # max over (2k+1)x(2k+1) window via shifted maxima (separable)
    p=np.pad(a,k,mode='edge'); m=a.copy()
    r=np.max(np.stack([p[k+i:k+i+a.shape[0],k:k+a.shape[1]] for i in range(-k,k+1)]),0)
    p=np.pad(r,k,mode='edge')
    return np.max(np.stack([p[k:k+a.shape[0],k+j:k+j+a.shape[1]] for j in range(-k,k+1)]),0)
def minf(a,k): return -maxf(-a,k)
def peaks(z,P,k):
    loc=(z==maxf(z,k)); prom=z-minf(z,3*k)   # height above local floor
    ys,xs=np.where(loc&(prom>=P)); return ys,xs
def hist(ys,xs,pix,dmax_nm=45,dmin_nm=5):
    R=int(np.ceil(dmax_nm/pix)); H=np.zeros((2*R+1,2*R+1))
    if len(ys)<2: return H,0
    order=np.argsort(ys); ys,xs=ys[order],xs[order]
    for i in range(len(ys)):
        j=np.arange(i+1,len(ys)); j=j[ys[j]-ys[i]<=R]
        dy=ys[j]-ys[i]; dx=xs[j]-xs[i]; ok=(np.abs(dx)<=R)&(np.hypot(dx,dy)*pix>=dmin_nm)&(np.hypot(dx,dy)*pix<=dmax_nm)
        # count (dy,dx) and (-dy,-dx) so the histogram is symmetric
        np.add.at(H,(dy[ok]+R,dx[ok]+R),1); np.add.at(H,(-dy[ok]+R,-dx[ok]+R),1)
    return H,len(ys)
for sid in sys.argv[1:]:
    d=np.load(C/f'{sid}.npz'); t=d['trace'].astype(float)
    cls,on,pix=int(d['degradation_class']),int(d['onset_line']),float(d['pixel_size_nm'])
    tip=str(d['tip_params'])
    z=t-np.median(t,1,keepdims=True); zp=np.pad(z,1,mode="edge"); z=sum(zp[1+i:1+i+z.shape[0],1+j:1+j+z.shape[1]] for i in (-1,0,1) for j in (-1,0,1))/9
    noise=1.4826*np.median(np.abs(np.diff(z[:97],axis=1)))/np.sqrt(2); P=max(5*noise,0.3)
    k=int(sys.argv[1]) if False else 4
    yb,xb=peaks(z[:97],P,k); Hb,nb=hist(yb,xb,pix)
    y0=(on+60) if on>=0 else 500; N=200 if pix==1 else 120
    ya,xa=peaks(z[y0:y0+N],P,k); Ha,na=hist(ya,xa,pix)
    # normalise: pairs per peak per line-of-window, smoothed 3x3
    def sm(H): 
        p=np.pad(H,1); return sum(p[1+i:1+i+H.shape[0],1+j:1+j+H.shape[1]] for i in (-1,0,1) for j in (-1,0,1))
    Hbn=sm(Hb)/max(nb,1); Han=sm(Ha)/max(na,1)
    ex=Han-Hbn; R=(ex.shape[0]-1)//2
    # score: best bin excess relative to the typical excess spread
    s=(ex.max()-np.median(ex))/(1.4826*np.median(np.abs(ex-np.median(ex)))+1e-3)
    i,j=np.unravel_index(np.argmax(ex),ex.shape)
    print(f"{sid} c{cls} {pix:.0f}nm on{on:4d} peaks base {nb:4d} after {na:4d} | ghost score {s:7.1f} at dy={(i-R)*pix:+.0f} dx={(j-R)*pix:+.0f} nm | {tip[:90]}",flush=True)
