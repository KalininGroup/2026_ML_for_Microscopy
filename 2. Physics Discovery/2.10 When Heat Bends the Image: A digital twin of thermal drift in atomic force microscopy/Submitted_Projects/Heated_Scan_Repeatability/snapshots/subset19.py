"""Subset of directly lagged probe contrasts. No access to a full thermometer record."""
from itertools import combinations
import numpy as np
import lag18 as lag

NAMES=('SW','SE','NW','NE')
AGES=(0,*lag._AGE)
PLANS={'+'.join(NAMES[i]for i in ix):ix for size in range(1,5)for ix in combinations(range(4),size)}
def schedule(g,p):
    # Source, thermal and lag constants are public. These tables have no measurements.
    return lag._thermal(g,p)
def predict(g,physical,indices,observations,cold,error_K,*,last=1800):
    """Time w output may only use recorded waits <=w. Raw records must have a verified cold datum."""
    ix=np.asarray(indices,int)
    n=len(ix);err=float(error_K)+1.e-10
    if (n<1 or n>4 or np.any(ix<0)or np.any(ix>3) or len(set(ix))!=n
        or not np.isfinite(err)or err<1.e-10 or not isinstance(last,int)or last>g.max_wait or last<0):
        raise ValueError('Temperature set or error bound is invalid')
    stops=np.asarray([x for x in AGES if x<=last],int)
    base=np.asarray(cold,float);y=np.asarray(observations,float)
    if base.shape!=(n,) or y.shape!=(len(stops),n) or not np.isfinite(base).all():
        raise ValueError('Expected the fixed report times and a complete cold baseline')
    raw=y-base
    invalid=(~np.isfinite(raw)).any(1)|(raw < -err).any(1)
    raw[invalid]=0.
    C,R,Mfast,Cerr,Rerr=physical
    pick=(4*np.arange(len(stops)-1)[:,None]+ix[None,:]).ravel()
    responses=R[:,pick,:];resid=Rerr[pick]
    observed=raw[1:].ravel()-g.carry0[pick]*np.tile(raw[0],len(stops)-1)
    error=resid+(1+g.carry0[pick])*err
    lower,upper=lag._support(C)
    lo=np.minimum(lower[:-1],lower[1:])-Cerr
    hi=np.maximum(upper[:-1],upper[1:])+Cerr
    l=np.zeros(len(g.clock)-1);u=np.ones_like(l)
    # Update the feasible set only at report times. Predict between releases.
    # Faster modes only shrink across further waits, by summation by parts.
    now=np.full(last+1,np.inf)
    for f,t in enumerate(stops):
        if invalid[f]:break
        if f:
            h=f*n
            X=responses[:,:h,:];obs=observed[:h];eps=error[:h]
            weights,clock_score=lag._duals(C,X,eps)
            l,u=lag._restrict(l,u,X,obs,eps,clock_score)
            a,b=lag._hull(l,u,lower[:-1],upper[:-1],lower[1:],upper[1:])
            lo=np.maximum(lo,a-Cerr);hi=np.minimum(hi,b+Cerr)
            a0,b0=lag._support(C[:-1]-weights@X[:-1]);a1,b1=lag._support(C[1:]-weights@X[1:])
            a,b=lag._hull(l,u,a0,b0,a1,b1)
            est=weights@obs;pad=Cerr+np.abs(weights)@eps+1.e-9
            lo=np.maximum(lo,est+a-pad);hi=np.minimum(hi,est+b+pad)
            l[np.any(lo>hi,axis=1)]=2.
        keep=np.flatnonzero(l<=u)
        if not len(keep):
            invalid[f]=True;break
        end=stops[f+1] if f+1<len(stops)else last+1
        ticks=np.repeat(np.arange(t,end),len(keep));names=np.tile(keep,end-t)
        cone=lag._curve(g,l,u,lo,hi,names,ticks).reshape(end-t,len(keep)).max(axis=1)
        now[t:end]=(cone+g.fast[t:end]@Mfast)*(1+1.e-10)+lag._NM
    bad=np.zeros(last+1,bool);bad[stops]=invalid;bad=np.maximum.accumulate(bad)
    old=np.min((raw+err)*g.gains[ix][None,:],axis=1)
    def carry(arr):
        before=np.full(last+1,np.inf);before[stops]=arr/g.carry[stops]
        return np.where(bad,np.inf,g.carry[:last+1]*np.minimum.accumulate(before))
    previous=carry(old)
    extra=g.carry[:last+1]*np.minimum.accumulate(now/g.carry[:last+1])
    return np.where(bad,np.inf,np.minimum(extra,previous)),previous,bad
