"""Noise-aware finite-support BTR. Independent estimate, no labels.
Villarrubia (1997) contact bound; exact early exits within a sampled site.
Physical regularization is a parametric upper-envelope fit, not differentiable BTR.
"""
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize
from functools import lru_cache
try:
    from numba import njit
    COMPILED=True
except Exception:
    COMPILED=False
    def njit(*args,**kwargs):
        return lambda f:f

@njit(cache=True,nogil=True)
def tighten(U,z,y,x,tol,dy,dx):
    # All feasible contacts considered unless one already proves no tightening.
    # Previous U immutable during a site update. Outside image => unconstrained.
    k=U.shape[0];h=k//2;n,m=z.shape;a=z[y,x];out=U.copy();updated=0
    for i in range(k):
        for j in range(k):
            if i==h and j==h:continue
            old=U[i,j];best=-np.inf
            for c in range(len(dy)):
                d=dy[c];e=dx[c]; yy=y+h-d+i-h;xx=x+h-e+j-h
                if yy<0 or yy>=n or xx<0 or xx>=m:
                    best=old;break
                v=z[yy,xx]+U[d,e]-a+tol
                if v>=old:
                    best=old;break
                if v>best:best=v
            if best<old:
                out[i,j]=best;updated+=1
    return out,updated

def tighten_numpy(U,z,y,x,tol,dy,dx):
    k=U.shape[0];h=k//2;n,m=z.shape;a=z[y,x];out=U.copy();best=np.full_like(U,-np.inf);pad=np.pad(z,2*h,constant_values=np.inf)
    from numpy.lib.stride_tricks import sliding_window_view
    w=sliding_window_view(pad[y:y+4*h+1,x:x+4*h+1],(k,k))
    for start in range(0,len(dy),32):
        d=dy[start:start+32];e=dx[start:start+32];best=np.maximum(best,np.max(w[2*h-d,2*h-e]+U[d,e,None,None],axis=0)-a+tol)
        if np.all(best>=U):break
    out=np.minimum(U,best);out[h,h]=0
    return out,int((out<U).sum())

def btr(z,h,tol=0.,sites=24,passes=4,diagnostics=False):
    z=np.ascontiguousarray(z,dtype='f4');k=2*h+1;U=np.zeros((k,k),'f4');n,m=z.shape
    if h<1 or min(n,m)<k+2:return (U,0,1.,0,0.) if diagnostics else (U,0,1.)
    core=z[h:n-h,h:m-h];mx=nd.maximum_filter(z,3,mode='nearest')[h:n-h,h:m-h];mn=nd.minimum_filter(z,size=k,mode='nearest')[h:n-h,h:m-h]
    loc=np.argwhere((core>=mx-1e-6)&(core-mn>max(tol,1e-5)))
    if not len(loc):return (U,0,1.,0,0.) if diagnostics else (U,0,1.)
    score=(core-mn)[tuple(loc.T)];order=np.argsort(-score,kind='stable')[:max(128,sites*8)];chosen=[]
    for ix in order:
        y,x=map(int,loc[ix]+h)
        if all((y-a)**2+(x-b)**2>=max(2,h//2)**2 for a,b in chosen):chosen.append((y,x))
        if len(chosen)>=sites:break
    # High-relief, sharply constrained sites first. All contacts, not a cap of 192.
    chosen.sort(key=lambda v:int(np.sum(z[v[0]-h:v[0]+h+1,v[1]-h:v[1]+h+1]>=z[v]-tol)))
    used=skipped=0;change=0.
    update=tighten if COMPILED else tighten_numpy
    for ipass in range(passes):
        change=0.
        for y,x in chosen:
            a=z[y,x];near=z[y-h:y+h+1,x-h:x+h+1][::-1,::-1];ids=np.argwhere(U>=a-near-tol-1e-6)
            if not len(ids):skipped+=1;continue
            # Highest possible bound first helps the exact early exit. Center first
            # on ties; no contact dropped. Feasibility and bound use same tolerance.
            rank=np.argsort(-(U[tuple(ids.T)]),kind='stable');ids=ids[rank];dy,dx=np.ascontiguousarray(ids[:,0]),np.ascontiguousarray(ids[:,1]);new,changed=update(U,z,y,x,float(tol),dy,dx);new[h,h]=0.
            change=max(change,float(np.max(U-new)));U=new;used+=1
        if change<max(1e-5,tol/10):break
    result=(U,used,skipped/max(1,used+skipped));return (*result,ipass+1,change) if diagnostics else result

@lru_cache(maxsize=32)
def coords(h,p):
    a=np.arange(-h,h+1)*p;return np.meshgrid(a,a)

def depth(r,R):
    ang=np.deg2rad(15.);t=R*np.cos(ang);return R-np.sqrt(np.maximum(0,R*R-np.minimum(r,t)**2))+np.maximum(r-t,0)/np.tan(ang)

def kernel(h,p,params,kind):
    x,y=coords(h,float(p));R,plate=params[:2];T=-np.maximum(depth(np.hypot(x,y),R)-depth(plate,R),0)
    if kind=='double':
        dx,dy,dz,R2=params[2:];T=np.maximum(T,-dz-depth(np.hypot(x-dx,y-dy),R2))
    return T.astype('f4')

def _safe_powell(fun, start, bounds, maxfev):
    # Preserve the original optimizer in normal cases; a degenerate Powell
    # direction can trigger a zero-size reduction in some SciPy versions.
    import warnings
    start=np.asarray(start,dtype=float)
    initial=float(fun(start))
    try:
        opt=minimize(fun,start,bounds=bounds,method='Powell',options={'maxiter':4,'maxfev':maxfev,'xtol':.3,'ftol':.005})
    except ValueError as exc:
        if 'zero-size array to reduction operation' not in str(exc): raise
        warnings.warn('BTR V3: degenerate Powell direction; using best discrete candidate', RuntimeWarning)
        return start
    q=np.asarray(opt.x,dtype=float)
    lo,hi=np.asarray(bounds,dtype=float).T
    if np.isfinite(opt.fun) and opt.fun<initial and np.isfinite(q).all() and np.all(q>=lo-1e-9) and np.all(q<=hi+1e-9): return q
    return start

def fit_candidates(U,p,tol,g,relief):
    """Robust regularized parameter fit to a finite-support BTR envelope.
    No equality claim: fit only constrained locations and penalize violations
    of the observed upper bound more than depth below it. Weak geometry prior.
    Return healthy, blunt, fracture, double hypotheses; independent forward
    verification later. Discrete multi-start + bounded Powell refinement.
    """
    h=len(U)//2;x,y=coords(h,float(p));rr=np.hypot(x,y);d=-U
    good=np.isfinite(d)&(d>max(.05,tol/3))&(d<max(4.,min(16.,relief+2*tol)))&(rr>0)
    # Include near-apex center and suspected secondary lobe if neighboring
    # constraints exist, not flat unconstrained exterior.
    good|=(rr<max(2*p,5.))&(nd.maximum_filter(d,3)>max(.05,tol/3))
    if np.sum(good)<8:return []
    scale=max(.15,tol);v=d[good];R0=float(np.clip(g[0] if np.isfinite(g[0]) else 12.,2,45));P0=float(np.clip(g[1] if np.isfinite(g[1]) else 6.,1,20))
    def objective(params,kind):
        K=kernel(h,p,params,kind);e=(-K[good]-v)/scale;violation=np.maximum(-e,0);below=np.maximum(e,0)
        # Huber, asymmetric constraint; clip large positive residual because
        # an unconstrained bound may be much broader than the true tip.
        return float(np.mean(2*(np.sqrt(1+violation**2)-1)+.35*np.minimum(below,8))+.015*(params[0]/45)**2)
    candidates=[]
    for kind,starts,bounds in [('healthy',[[2.,0.]],[(2.,2.),(0.,0.)]),('blunt',[[R0,0.],[8.,0.],[30.,0.]],[(2.,45.),(0.,0.)]),('fracture',[[R0,P0],[15.,10.],[30.,4.]],[(2.,45.),(0.,20.)])]:
        best=min(starts,key=lambda q:objective(q,kind));res=best
        if kind!='healthy':
            res=_safe_powell(lambda q:objective(q,kind),best,bounds,48)
        candidates.append((kind,kernel(h,p,res,kind),objective(res,kind),np.asarray(res)))
    # Secondary proposals from independent extrema in the envelope. Retain
    # multiple directions and refine geometry locally; never use truth.
    maxima=(U>=nd.maximum_filter(U,3)-1e-6)&(rr>=max(2*p,4.))&(rr<=min(44.,h*p-p))&(d<4.)
    ids=np.argwhere(maxima);proposals=[]
    for iy,ix in ids:
        f=np.linspace(0,1,20);s=nd.map_coordinates(U,[h+(iy-h)*f,h+(ix-h)*f],order=1);prom=float(U[iy,ix]-s.min())
        if prom>max(.12,tol/3):proposals.append((prom, float(x[iy,ix]),float(y[iy,ix]),float(d[iy,ix])))
    proposals.sort(reverse=True);best=None
    for _,dx,dy,dz in proposals[:4]:
        q=[2.,0.,dx,dy,max(0.,dz),4.];loss=objective(q,'double')
        if best is None or loss<best[0]:best=(loss,q)
    if best:
        _,q=best;span=max(p,2.);b=[(2.,8.),(0.,0.),(max(-h*p,q[2]-span),min(h*p,q[2]+span)),(max(-h*p,q[3]-span),min(h*p,q[3]+span)),(0.,4.),(2.,10.)]
        res=_safe_powell(lambda q:objective(q,'double'),q,b,64);candidates.append(('double',kernel(h,p,res,'double'),objective(res,'double'),np.asarray(res)))
    return candidates
