"""Frozen intermediate vetoes. Reports can only occur on pairs 4, 8 and 16."""
import numpy as np
from scipy.special import expit
from .controller import harmonic,stats
from . import policies
ORIGINAL=('wait','compact','projection','generous','quadratic','guarded','consensus',
      'stable_compact','stable_quadratic','stable_physical','bright_compact','rescue','rescue_quadratic','rescue_bright','double_lock')
EXTRA=tuple(i for i in range(1,16) if i not in (4,8))
SPARSE=(2,6,12)
EXT=('boost','logit','peak','capacity')
COMB={'union':'boost','simple_union':'logit','analytic_union':'peak'}
ARMS=ORIGINAL+EXT+('sparse',)+tuple(COMB)
BASE=ARMS.index('rescue_bright')

def physical(hist,qi):
    """Upper estimate assumes per-arm future power never exceeds its observed peak."""
    h=hist[...,:2];n=hist.shape[1]
    u=harmonic(qi+(16-n)*h.max(1))
    bright=np.min(np.sqrt(h/hist[...,2:]),axis=(1,2))>=.12
    return u,bright


def features(x,qi,physical_cache=None):
    n=x.shape[1]
    h=x[...,:2];c=x[...,2:]; v=np.sqrt(h/c)
    u,bright=physical(x,qi) if physical_cache is None else physical_cache
    # Differences and trends are zero on a singleton prefix.
    rate=h.mean(1);tail=h[:,-2:].mean(1)
    coeff=np.arange(n,dtype=float)-(n-1)/2
    slopes=(h*coeff[None,:,None]).sum(1)/max(.5,coeff@coeff)
    change=np.abs(np.diff(h,axis=1)).mean(1) if n>=2 else np.zeros_like(rate)
    views=[qi,harmonic(qi),u,bright,harmonic(qi+(16-n)*rate),harmonic(qi+(16-n)*tail),
           np.min(v,axis=(1,2)),np.max(v,axis=(1,2)),v.mean(1),v.std(1),v.min(1),
           v.max(1),v[:,0],v[:,-1],c.mean(1),c.std(1),c[:,-1],rate,h.std(1),
           h.max(1),h.min(1),h[:,0],h[:,-1],tail,slopes,change,harmonic(h).std(1)]
    out=np.column_stack(views)
    assert np.isfinite(out).all()
    return out


def one_tree(row,forest):
    y=forest['offset']
    for tree in forest['trees']:
        step=tree[0]
        while len(step)==4:
            j,t,l,r=step
            step=tree[l if row[j]<=t else r]
        y+=step[0]
    return float(expit(y))


def predict(x,model,name):
    if name=='logit':
        # Fixed rowwise sum avoids batch-dependent BLAS branch boundaries.
        return expit((((x-model['mu'])/model['sd'])*model['w']).sum(1)+model['bias'])
    return np.fromiter((one_tree(row,model) for row in x),float,count=len(x))


def schedule_one(x,name):
    """Evaluate just the scheduled estimators the deployed arm needs."""
    if name=='wait':return False
    h=x[:,:2];n=len(x)
    if name in ('projection','generous','stable_physical'):
        bright=bool(np.min(np.sqrt(h/x[:,2:]))>=.12)
        if not bright:return False
        power_factor=1 if name=='projection' else 1.5625
        if name=='stable_physical':
            a=np.sqrt(h)
            if np.max(a.std(0)/a.mean(0))>.055:power_factor=1
        return harmonic(h.sum(0)+(16-n)*power_factor*h.max(0))<64
    def quad():
        q=policies.Q[str(n)]
        u=(stats(x)-q['center'])/q['scale']
        return expit(((np.r_[u,u[policies.I]*u[policies.J]]-q['mean2'])/q['scale2'])@np.asarray(q['coef'])+q['bias'])<policies.Q['cutoff']
    def boost():
        return policies.compact.predict(x,policies.TREE)<policies.TREE['threshold']
    if name=='compact':return boost()
    if name=='quadratic':return quad()
    if name=='consensus':return boost() and quad()
    bright=bool(np.min(np.sqrt(h/x[:,2:]))>=.12)
    generous=bright and harmonic(h.sum(0)+(16-n)*1.5625*h.max(0))<64
    if name=='rescue_bright':return (not bright or generous) and boost()
    if name=='bright_compact':return generous if bright else boost()
    if name=='double_lock':return generous and boost()
    if name=='guarded':return boost() and (generous or quad())
    a=np.sqrt(h)
    stable=bright and np.max(a.std(0)/a.mean(0))<=.055
    if name=='rescue':return (not stable or generous) and boost()
    if name=='rescue_quadratic':return (not stable or generous) and quad()
    if name=='stable_compact':return generous if stable else boost()
    if name=='stable_quadratic':return generous if stable else quad()
    raise ValueError(name)


def serial(observed,name,models,cuts):
    """Deployable unbatched logic for one field. Requests only paid observations."""
    from .measure import observe,image
    it=iter(observed)
    arm=ARMS.index(name)
    hist=[];wave=np.zeros((2,128,128),complex)
    num=den=np.zeros(2)
    for n in range(1,17):
        row,z=observe(next(it));wave+=z;hist.append(row)
        h,c=row[:2],row[2:]
        w=np.clip(np.sqrt(h/c),.002,.65)
        num=num+w*np.sqrt(c*h);den=den+c*w**2
        b=num**2/np.maximum(den,1e-14);val=float(harmonic(b))
        if n in (4,8,16):
            if val>=64:return n,True,image(wave)
            if n==16:return n,False,image(wave)
            if name=='wait':continue
            x=np.asarray(hist)
            if schedule_one(x,'rescue_bright' if arm>=15 else name):
                return n,False,image(wave)
        elif arm>=15 and val<64 and (name!='sparse' or n in SPARSE):
            m='boost' if name=='sparse' else name
            x=np.asarray(hist)[None]
            if m in COMB:
                # Compute the cheaper veto first. No score is skipped on an unresolved prefix.
                u,bright=physical(x,b[None])
                if bright[0] and u[0]<cuts['capacity']:return n,False,image(wave)
                m=COMB[m]
                if m=='peak':score=u[0]
                else:score=predict(features(x,b[None],(u,bright)),models[str(n)][m],m)[0]
            elif m in ('peak','capacity'):
                v,g=physical(x,b[None])
                score=v[0] if m=='peak' or g[0] else np.inf
            else:score=predict(features(x,b[None]),models[str(n)][m],m)[0]
            if score<cuts[m]:return n,False,image(wave)
    raise RuntimeError('no terminal')
