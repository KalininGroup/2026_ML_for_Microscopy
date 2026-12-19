from pathlib import Path
import numpy as np,time,hashlib,sys
from scipy.ndimage import gaussian_filter1d
base=Path(__file__).resolve().parent
physical=base
assert hashlib.sha256((physical/'lattice.py').read_bytes()).hexdigest()=='47d12ed6a1e5ca72deba9a8b0464b3ad94e163bc324ad3b767847e81d37081f2'
sys.path.insert(0,str(physical))
import lattice
N=1024
P=52429;T=209715;Q=262144
def designs(ix):
    y,x=np.ogrid[:N,:N]
    seed=[39199442,ix]
    out=[]
    for code,step,slope,n in [(8,5,2,T),(10,4,7,Q)]:
        rng=np.random.default_rng(seed+[code])
        phase=rng.integers(40,size=8,dtype=np.int32)[y//128]
        mask=(x+slope*y+phase)%step==0
        gap=int(mask.sum())-n
        if gap:mask.flat[rng.choice(np.flatnonzero(mask if gap>0 else ~mask),abs(gap),replace=False)]=gap<0
        out.append(mask)
        if code==8:ph=phase
    a,b=out
    extra=b&~a&((x+2*y+ph)%5==2)
    gap=int(extra.sum())-(Q-T)
    if gap:extra.flat[np.random.default_rng(seed+[404]).choice(np.flatnonzero(extra if gap>0 else b&~a&~extra),abs(gap),replace=False)]=gap<0
    initial=np.zeros_like(a)
    initial.flat[np.random.default_rng(seed+[22]).choice(np.flatnonzero(a),P,replace=False)]=True
    return {'pilot':initial,'A20':a,'A25':a|extra,'B25':b}
def candidate(g,role):
    if role=='se':return g['xy']
    if role=='w':return g['wxy']
    w=g['w_offset'];s=g['offset']
    off=s+(s-w)
    q=lattice.IJ@g['basis']+off
    q[:,0]+=np.interp(q[:,1],lattice.PIX,g['drift'])
    return q[((q>=0)&(q<N)).all(1)]
def nominal():
    B=np.array([[8*np.sqrt(3),-8.],[0,16.]])
    g=dict(offset=np.array([512.,512.]),w_offset=np.array([512.-16/np.sqrt(3),512.]),drift=np.zeros(N),basis=B)
    for name,off in [('xy',g['offset']),('wxy',g['w_offset'])]:
        q=lattice.IJ@B+off;g[name]=q[((q>=0)&(q<N)).all(1)]
    return g
def stencil(xy,r=5):
    dy,dx=np.mgrid[-r:r+1,-r:r+1].reshape(2,-1)
    x,y=np.floor(xy).astype(np.int32).T
    a=x[:,None]+dx.astype(np.int32);b=y[:,None]+dy.astype(np.int32)
    d=((a+.5-xy[:,0,None])**2+(b+.5-xy[:,1,None])**2).astype(np.float32)
    yes=(a>=0)&(b>=0)&(a<N)&(b<N)&(d<=(r+.25)**2)
    d[~yes]=np.inf
    return np.where(yes,b*N+a,0),d
def controls(pilot,g):
    m=pilot.copy()
    for role in ('w','hollow'):
        ids,d=stencil(candidate(g,role),2)
        d[m.ravel()[ids]]=np.inf
        idx=d.argmin(1);rows=np.arange(len(idx));ok=np.isfinite(d[rows,idx])
        picked=ids[rows[ok],idx[ok]]
        m.flat[picked]=True
    return m
def allocate(pilot,g,name,budget=T,early=None):
    if name=='nominal':g=nominal()
    m=controls(pilot,g) if name in ('nominal','balanced','matched') else pilot.copy()
    ids,d=stencil(g['xy'])
    measured=m.ravel()[ids]
    gain=np.exp(-d/8)
    if name=='rank':
        gain*=np.exp(np.clip(early,-3,3)[:,None])
    elif name in ('nominal','balanced'):
        order=np.argsort(d,axis=1)
        info=(gain*measured).sum(axis=1,keepdims=True)
        gain[measured]=0.
        ids=np.take_along_axis(ids,order,axis=1)
        gain=np.take_along_axis(gain,order,axis=1)
        gain=gain/(.1+info+np.cumsum(gain,axis=1))
        measured=m.ravel()[ids]
    gain[measured]=0.
    count=budget-int(m.sum())
    keep=np.argpartition(-gain.ravel(),count-1)[:count]
    assert gain.ravel()[keep].min()>0
    m.flat[ids.ravel()[keep]]=True
    assert m.sum()==budget and (m[pilot]).all()
    return m
def with_values(g,mask,raw):
    # The common pilot supplies normalization as well as geometry. New readings only at the final mask.
    y,x=g['_y'],g['_x']
    pilot=raw[y,x].astype(float)
    smooth=lambda v:gaussian_filter1d(v.astype(float),12.,mode='nearest')
    den=smooth(np.bincount(y,minlength=1024))
    mu=smooth(np.bincount(y,pilot,minlength=1024))/den
    sd=np.sqrt(np.maximum(smooth(np.bincount(y,pilot*pilot,minlength=1024))/den-mu**2,1.e-20))
    y,x=np.nonzero(mask)
    return dict(g,_y=y,_x=x,_obs=(raw[y,x]-mu[y])/sd[y])
def expose(raw,m):
    z=np.full(m.shape,np.nan,np.float32)
    z[m]=raw[m]
    return z
