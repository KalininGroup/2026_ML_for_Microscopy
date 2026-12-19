"""IntelliProbe causal dense replica and texture representation."""
import numpy as np
from scipy import ndimage as ndi
from scipy.fft import rfft2,irfft2,fftshift,next_fast_len
from intelliprobe_features import level, STEP, EPS
VERSION='IP-dense-texture-v1'
GRID=33; CHANNELS=15

def correlation(x,y=None):
    x=x-x.mean()
    if y is None:y=x
    else:y=y-y.mean()
    n,w=x.shape;sh=(next_fast_len(2*n),next_fast_len(2*w))
    A=rfft2(x,s=sh);B=rfft2(y,s=sh)
    c=fftshift(irfft2(A*np.conj(B),s=sh))
    cy,cx=np.array(c.shape)//2
    yy,xx=np.ogrid[-cy:c.shape[0]-cy,-cx:c.shape[1]-cx]
    overlap=np.maximum(1,(n-abs(yy))*(w-abs(xx)))
    c=c/(overlap*np.sqrt(max(float(np.mean(x*x)*np.mean(y*y)),EPS)))
    return np.clip(c,-1,1)

def physical_grid(a,p,h,w):
    cy,cx=np.array(a.shape)//2
    d=np.linspace(-40,40,GRID)/p
    yy,xx=np.meshgrid(d,d,indexing='ij')
    # Unobserved shifts are masked, not treated as observed correlation.
    valid=(np.abs(yy)<=.65*h)&(np.abs(xx)<=.65*w)
    z=ndi.map_coordinates(a,np.stack([yy+cy,xx+cx]),order=1,mode='constant',cval=0.,prefilter=False)
    return np.where(valid,z,0).astype('f4')

def dense(t,r,p):
    t=np.asarray(t,dtype='f4');r=np.asarray(r,dtype='f4')
    h,w=t.shape
    a,_,_=level((t+r)*.5);b,_,_=level(t);c,_,_=level(r)
    tiles=[]
    for j in range(4):
        sl=slice(j*w//4,(j+1)*w//4)
        z=a[:,sl];zt=b[:,sl];zr=c[:,sl]
        sm=ndi.gaussian_filter(z,.55)
        hp=sm-ndi.gaussian_filter(sm,max(.8,3/p))
        hi=np.maximum(sm-np.quantile(sm,.75),0)
        gy,gx=np.gradient(sm);edge=np.hypot(gy,gx)
        th=zt-ndi.gaussian_filter(zt,max(.8,3/p))
        rh=zr-ndi.gaussian_filter(zr,max(.8,3/p))
        # Peak-conditioned correlation: preserves asymmetric "satellite" features
        # next to prominent summits, not merely rotation-invariant power.
        peaks=(sm==ndi.maximum_filter(sm,size=5))&(sm>np.quantile(sm,.8))
        pk=peaks.astype('f4')
        maps=[correlation(hp),correlation(hi),correlation(edge),
              .5*(correlation(th,rh)+correlation(rh,th)),
              correlation(sm,pk)]
        tiles.append(np.stack([physical_grid(v,p,h,z.shape[1]) for v in maps]))
    A=np.stack(tiles)
    return np.median(A,axis=0).astype('f4')

class TextureBank:
    def __init__(self,pitch):self.p=float(pitch);self.maps=[]
    def update(self,t,r):
        m=dense(t,r,self.p);self.maps.append(m);A=np.asarray(self.maps)
        reference=A[:min(len(A),8)].mean(0)
        prior=A[max(0,len(A)-12):max(1,len(A)-3)].mean(0)
        x=np.concatenate([m,(m-reference)*.5,(m-prior)*.5],axis=0)
        return np.round(np.clip(x,-1,1)*127).astype(np.int8)

def extract_dense(t,r,p):
    bank=TextureBank(p)
    return np.stack([bank.update(t[max(0,e-64):e],r[max(0,e-64):e]) for e in range(STEP,len(t)+1,STEP)])
