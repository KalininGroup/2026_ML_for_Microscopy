"""Estimate the image's translation lattice (projected primitive cell) from a 256x256 STEM image via normalized autocorrelation."""
import numpy as np
from scipy.ndimage import maximum_filter
PX=0.05; N=256; P=512
_M=np.ones((N,N)); _FM=np.fft.rfft2(_M,s=(P,P)); _OV=np.fft.fftshift(np.fft.irfft2(_FM*np.conj(_FM),s=(P,P)))
def ncc_map(I):
    J=I.astype(float)-np.median(I)
    FJ=np.fft.rfft2(J,s=(P,P)); FJ2=np.fft.rfft2(J*J,s=(P,P))
    c=np.fft.fftshift(np.fft.irfft2(FJ*np.conj(FJ),s=(P,P)))
    Sa=np.fft.fftshift(np.fft.irfft2(FJ2*np.conj(_FM),s=(P,P))); Sb=np.fft.fftshift(np.fft.irfft2(_FM*np.conj(FJ2),s=(P,P)))
    return c/np.sqrt(np.maximum(Sa*Sb,1e-9))
def parab(v,i):  # offset of parabola vertex given values at i-1,i,i+1
    d=v[i-1]-2*v[i]+v[i+1]; return 0.0 if abs(d)<1e-12 else 0.5*(v[i-1]-v[i+1])/d
def estimate(I,tmin=18,min_overlap=0.10,rel=0.88,cmin=0.35):
    C=ncc_map(I); yy,xx=np.indices(C.shape); cy=cx=P//2
    r=np.hypot(yy-cy,xx-cx); valid=(_OV>=min_overlap*N*N)&(r>=tmin)
    Cm=np.where(valid,C,-1)
    pk=(Cm==maximum_filter(Cm,size=7))&(Cm>cmin)&(yy>=cy)   # half-plane (y>=0)
    ys,xs=np.nonzero(pk)
    if len(ys)==0: return None
    cmax=Cm[ys,xs].max(); sel=Cm[ys,xs]>=rel*cmax
    cand=[]
    for y,x in zip(ys[sel],xs[sel]):
        dy=parab(Cm[:,x],y) if 0<y<P-1 else 0; dx=parab(Cm[y,:],x) if 0<x<P-1 else 0
        cand.append((np.hypot(y+dy-cy,x+dx-cx),np.array([x+dx-cx,y+dy-cy]),Cm[y,x]))   # vector (x,y) in px
    cand.sort(key=lambda z:z[0]); v1=cand[0][1]
    v2=None
    for n,v,c in cand[1:]:
        cr=abs(v1[0]*v[1]-v1[1]*v[0])/(np.linalg.norm(v1)*np.linalg.norm(v))
        if cr>0.25: v2=v;break
    if v2 is None: return dict(ok=False,cmax=cmax,v1=v1*PX)
    # Gauss reduction
    a,b=v1.copy(),v2.copy()
    for _ in range(20):
        if a@a>b@b: a,b=b,a
        mu=round((a@b)/(a@a)); 
        if mu==0: break
        b=b-mu*a
    if a@a>b@b: a,b=b,a
    la,lb=np.linalg.norm(a)*PX,np.linalg.norm(b)*PX; th=np.degrees(np.arccos(abs(a@b)/np.linalg.norm(a)/np.linalg.norm(b))); th=min(th,180-th)
    return dict(ok=True,cmax=cmax,l1=la,l2=lb,th=th,a=a*PX,b=b*PX)
