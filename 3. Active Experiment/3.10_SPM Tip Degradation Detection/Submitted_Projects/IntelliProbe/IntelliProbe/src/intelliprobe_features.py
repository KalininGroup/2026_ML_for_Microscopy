"""IntelliProbe native morphology features. Each update uses only received rows."""
import numpy as np
from scipy import ndimage as ndi
from scipy.fft import rfft2, irfft2, fftshift, next_fast_len

STEP=8
EPS=1e-7
VERSION='IP-native-v1'

def q(x,p=(.1,.5,.9),axis=None):
    return np.quantile(x,p,axis=axis)

def rms(x,axis=None):
    return np.sqrt(np.mean(x*x,axis=axis)+EPS)

def level(x):
    # Independent line offsets and linear tilt; retain offsets separately.
    xx=np.linspace(-1,1,x.shape[-1],dtype=np.float32)
    mean=x.mean(-1,keepdims=True)
    slope=np.mean(x*xx,axis=-1,keepdims=True)/np.mean(xx*xx)
    return x-mean-slope*xx,mean[:,0],slope[:,0]

def normlog(x):
    return np.sign(x)*np.log1p(np.abs(x))

def line_block(t,r,p):
    z=(t+r)*.5
    a,off,sl=level(z)
    d,_,_=level(t-r)
    g=np.diff(a,axis=1)/p
    c=np.diff(g,axis=1)/p
    at,_,_=level(t); ar,_,_=level(r)
    gt=np.diff(at,axis=1); gr=np.diff(ar,axis=1)
    ss=np.maximum(q(a,(.9,),axis=1)[0]-q(a,(.1,),axis=1)[0],.02)
    # Height distributions, asymmetry, flat tops, trace/retrace differential and directional feedback.
    rows=[]
    for j in range(4):
        slc=slice(j*a.shape[1]//4,(j+1)*a.shape[1]//4)
        aa=a[:,slc]; dd=d[:,slc]; gg=np.diff(aa,axis=1)/p; cc=np.diff(gg,axis=1)/p
        hp=aa-ndi.gaussian_filter1d(aa,max(.6,2.5/p),axis=1)
        quant=q(aa,(.02,.1,.25,.5,.75,.9,.98),axis=1).T
        amp=np.maximum(quant[:,-1]-quant[:,0],.02)
        high=aa>quant[:,-2,None]
        flat=(abs(gg)<(.025*amp[:,None]/p))
        curvature=abs(cc)
        topflat=np.mean(flat & high[:,1:],axis=1)
        runs=np.sum(np.diff(high.astype(np.int8),axis=1)>0,axis=1)+1
        v=np.column_stack([amp,rms(aa,1),rms(gg,1),rms(cc,1),rms(hp,1),rms(dd,1),
             (quant[:,6]-quant[:,4])/amp,(quant[:,2]-quant[:,0])/amp,
             q(abs(gg),(.5,.9,.99),1).T,q(curvature,(.5,.9,.99),1).T,
             topflat,np.mean(flat,1),runs/aa.shape[1],p*np.sum(high,axis=1)/runs,
             rms(gg,1)/(amp/p+EPS),rms(cc,1)/(amp/p**2+EPS),rms(dd,1)/amp])
        rows.append(v)
    B=np.stack(rows,axis=1)
    # Fast evidence from the newest eight rows, aggregated across the surface.
    raw=np.r_[np.median(B,axis=(0,1)),np.quantile(B,.85,axis=(0,1)),
           np.std(B,axis=(0,1)),q(abs(np.diff(off))),q(abs(sl)),
           q(np.abs(np.diff(z,axis=0)).mean(1)),q(np.abs(np.diff(a,axis=0)).mean(1)),
           q(np.mean(gt*gr,1)/(rms(gt,1)*rms(gr,1)+EPS)),
           q(rms(gt-gr,1)/(rms(gt+gr,1)+EPS)),q(ss)]
    return normlog(raw).astype('f4')

def ac_map(z):
    n,w=z.shape
    shape=(next_fast_len(2*n),next_fast_len(2*w))
    z=z-z.mean()
    # Zero padding to avoid wraparound; normalize overlap count.
    f=rfft2(z,s=shape)
    ac=fftshift(irfft2(abs(f)**2,s=shape))
    cy,cx=np.array(ac.shape)//2
    yy,xx=np.ogrid[-cy:ac.shape[0]-cy,-cx:ac.shape[1]-cx]
    overlap=np.maximum(1,(n-abs(yy))*(w-abs(xx)))
    ac=ac/overlap; return np.clip(ac/(max(ac[cy,cx],EPS)),-1,1).astype('f4')

def replica(t,r,p):
    # Multi-contrast, independent tiles. A shared translation of topographic summits,
    # high-pass relief and edges carries stronger evidence than a single autocorrelation peak.
    a,_,_=level((t+r)*.5); dt,_,_=level(t); dr,_,_=level(r)
    m,w=a.shape
    maps=[]; trmaps=[]; stats=[]
    for j in range(4):
        s=slice(j*w//4,(j+1)*w//4)
        z=a[:,s]
        sm=ndi.gaussian_filter(z,.55)
        hp=sm-ndi.gaussian_filter(sm,max(.8,3.0/p))
        hi=np.maximum(sm-np.quantile(sm,.75),0)
        gy,gx=np.gradient(sm)
        edge=np.hypot(gx,gy)
        maps.append(np.stack([ac_map(hp),ac_map(hi),ac_map(edge)]))
        # Compare independent trace and retrace peak maps.
        x=dt[:,s];y=dr[:,s]
        trmaps.append(np.stack([ac_map(x-ndi.gaussian_filter(x,max(.8,3/p))),
                               ac_map(y-ndi.gaussian_filter(y,max(.8,3/p)))]))
        relief=max(float(np.quantile(sm,.95)-np.quantile(sm,.05)),.02)
        top=sm>=np.quantile(sm,.85)
        stats.append([relief,rms(hp),rms(edge),rms(edge)/(relief+EPS),
                      np.mean(edge[top])/(relief+EPS),np.mean(edge<.025*relief),
                      np.mean(top & (edge<.02*relief)),rms(gy)/(rms(gx)+EPS),
                      np.mean(hi),np.mean(hi**2)])
    A=np.stack(maps); TR=np.stack(trmaps)
    cy,cx=np.array(A.shape[-2:])//2
    yy,xx=np.ogrid[-cy:A.shape[-2]-cy,-cx:A.shape[-1]-cx]; rad=np.hypot(yy*p,xx*p)
    # Both displacement components, axial symmetry, and sufficient overlap.
    mask=(rad>=max(3,1.4*p))&(rad<=65)&(abs(yy)<m*.60)&(abs(xx)<w/12)&((yy>0)|((yy==0)&(xx>0)))
    pool=np.median(A,axis=0)
    consensus=np.mean(pool,axis=0)
    out=[]
    for u in (pool[0],pool[1],pool[2],consensus):
        local=(u==ndi.maximum_filter(u,size=3))
        v=np.where(mask&local,u,-2)
        iy,ix=np.unravel_index(v.argmax(),v.shape)
        val=float(v[iy,ix])
        if val<=-1.5:
            out.extend([0]*15);continue
        vals=A[:,:,iy,ix]; tr=TR[:,:,iy,ix]
        dy=(iy-cy)*p;dx=(ix-cx)*p; rr=max(np.hypot(dx,dy),EPS)
        out.extend([val,rr/65,abs(dx)/65,abs(dy)/65,(dx*dx-dy*dy)/rr**2,2*dx*dy/rr**2,
                    np.mean(vals),np.min(np.median(vals,0)),np.std(vals),np.mean(vals>.1),
                    np.mean(tr),np.min(np.median(tr,0)),np.mean(abs(tr[:,0]-tr[:,1])),
                    np.mean((tr[:,0]>.08)&(tr[:,1]>.08)),np.mean(v[mask]>.15)])
    stats=np.asarray(stats)
    out=np.r_[out,normlog(np.median(stats,0)),normlog(np.std(stats,0))]
    return np.asarray(out,'f4')

class NativeBank:
    def __init__(self,pitch):
        self.p=float(pitch);self.raw=[];self.features=[]
    def update(self,t,r):
        # t/r contain up to 64 rows, including latest full 8-row block.
        t=np.asarray(t,dtype='f4');r=np.asarray(r,dtype='f4')
        if len(t)<STEP or t.shape!=r.shape:raise ValueError('Native window shape')
        v=np.r_[line_block(t[-STEP:],r[-STEP:],self.p),replica(t,r,self.p)]
        v=np.nan_to_num(v,nan=0,posinf=0,neginf=0)
        self.raw.append(v); a=np.asarray(self.raw)
        # First 64 rows, previous local interval, short/long temporal integration.
        ref=a[:min(8,len(a))]
        refmean=ref.mean(0)
        scale=np.maximum(np.std(ref,0),.025)
        fast=a[-2:].mean(0);slow=a[-8:].mean(0)
        prior=a[max(0,len(a)-16):max(1,len(a)-4)]
        past=prior.mean(0)
        delta=np.clip((fast-refmean)/scale,-12,12)
        dslow=np.clip((slow-refmean)/scale,-12,12)
        change=np.clip((fast-past)/scale,-12,12)
        x=np.r_[v,fast,slow,delta,dslow,change,self.p]
        x=np.nan_to_num(x,nan=0,posinf=0,neginf=0).astype('f4')
        self.features.append(x)
        return x

def extract(t,r,p):
    assert len(t)%STEP==0 and t.shape==r.shape
    bank=NativeBank(p)
    for e in range(STEP,len(t)+1,STEP):
        bank.update(t[max(0,e-64):e],r[max(0,e-64):e])
    return np.stack(bank.features)

def augment(t,r,p,seed,kind):
    """Matched healthy surface perturbations. Not additional experimental scans."""
    rng=np.random.default_rng(seed)
    n=len(t); onset=int(rng.integers(8, max(9,n//8-5)))*8
    z=(t+r)*.5
    # Keep real trace/retrace noise; apply matched geometry to the underlying relief.
    smooth=ndi.gaussian_filter(z,.65)
    lo=max(1,int(round(3/p)));hi=max(lo+1,int(round(45/p)))
    dx=int(rng.integers(-hi,hi+1));dy=int(rng.integers(-hi,hi+1))
    if dx==0 and dy==0:dx=lo
    h=float(rng.uniform(.05,3.5)); radius=float(rng.uniform(5,40))
    if kind==0: # hard negative: stationary periodic surface / gain or feedback discontinuity.
        delta=np.zeros_like(z)
        if rng.random()<.5:delta+=rng.uniform(-.25,.25)*np.sin(np.arange(z.shape[1])[None,:]*rng.uniform(.02,.4))
        delta*=np.arange(n)[:,None]>=onset
    elif kind==3:
        shifted=ndi.shift(smooth,(dy,dx),order=1,mode='nearest',prefilter=False)
        delta=np.maximum(smooth,shifted-h)-smooth
    elif kind in (1,2):
        # Parabolic broadening versus flattened/fractured tip geometry.
        k=int(np.clip(round(radius/p*.5),1,15))
        yy,xx=np.ogrid[-k:k+1,-k:k+1]
        if kind==1:
            shape=-(xx*xx+yy*yy)*p*p/(2*radius)
            dil=ndi.grey_dilation(smooth,structure=shape)
            ramp=np.clip((np.arange(n)-onset+1)/rng.uniform(24,120),0,1)[:,None]
            delta=(dil-smooth)*ramp
        else:
            foot=(xx*xx+yy*yy<=k*k)
            delta=ndi.maximum_filter(smooth,footprint=foot)-smooth
    else:
        shifted=ndi.shift(smooth,(dy,dx),order=1,mode='nearest',prefilter=False)
        second=ndi.shift(smooth,(-dy//2,dx//2),order=1,mode='nearest',prefilter=False)
        delta=np.maximum(np.maximum(smooth,shifted-h),second-h*.35)-smooth
    delta[:onset]=0
    # The absolute height offset is randomized and not a proxy for class.
    delta[onset:]+=rng.uniform(-.18,.18)
    return (t+delta).astype('f4'),(r+delta).astype('f4'),onset if kind else -1
