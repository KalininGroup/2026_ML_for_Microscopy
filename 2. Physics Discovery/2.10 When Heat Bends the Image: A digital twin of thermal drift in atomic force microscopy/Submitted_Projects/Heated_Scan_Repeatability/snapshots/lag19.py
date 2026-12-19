"""Certified thermal restart from the complete four-channel temperature history.

No trial code, data or learned parameters.  See METHOD.md for the exact box.
The linear programs only propose signed contrast weights. Endpoint support
and an independent interpolation remainder certify the resulting bounds.
"""
from types import SimpleNamespace
import warnings
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import linprog, OptimizeWarning


FIRST = 96. + .525/128.
_LO, _HI, _BOX = .95, 1.05, .05
_LAGS = (1.2,1.9,2.6,3.3)
_LOOK = 64
_END = 1800


def prepare(m):
    """Prepare once from the same nominal m as rescan15.setup()."""
    rates,U,D,A=(np.asarray(m[k],float) for k in ("r","U","D","A"))
    ids=np.asarray(m["ids"],int)
    s=np.asarray(m["n"].S,float)
    if (rates.shape!=(40,) or U.shape!=(40,40) or D.shape!=(40,6) or
        A.shape!=(6,3) or s.shape!=(40,) or tuple(ids)!=(0,8,27,35) or
        not all(np.isfinite(v).all() for v in (U,rates,D,A,s)) or
        np.any(np.diff(rates)<=0) or rates.min()<=0 or np.any(s<0) or
        np.count_nonzero(s)!=36 or not np.allclose(D@A,m["n"].P,atol=1.e-12,rtol=0)):
        raise ValueError("Require the calibrated 40-node, 36-contact, four-probe model")
    sites=U[s>0].T*s[s>0]
    obs=U[ids]
    W=U.T@D
    E=_BOX*np.abs(A)
    load=np.abs(W@A)+np.abs(W)@E
    mass=_HI*np.sum(abs(sites),axis=1)
    # Exact positive or negative lobe area in the second rate derivative
    # of r exp(-r lambda t). Nonnegative input is required.
    curvature=(4*np.exp(-2.)/_LO**2)*mass/rates
    w=np.arange(_END+1)
    return SimpleNamespace(r=rates,sites=sites,obs=obs,W=W[:4],A=A,E=E,
            load=load[:4],alpha=np.exp(-1/np.asarray(_LAGS)),
            cpad=curvature[:4],ypad=np.abs(obs)@curvature,
            tail=np.exp(-_LO*(w[:,None]+FIRST)*rates[4:])@(
                np.linalg.norm(load[4:],axis=1)*mass[4:]/rates[4:]),
            carry=np.exp(-_LO*rates[0]*w),
            probe=np.array([312.911,62.399,312.112,54.865]))


def _profile(knots):
    p=np.asarray(knots,float)
    if (p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all() or
        p[0,0]!=0 or p[-1,0]!=int(p[-1,0]) or not 1<=p[-1,0]<=2048 or
        p[0,1]!=0 or p[-1,1]!=0 or p[:,1].min()<0 or np.any(np.diff(p[:,0])<=0)):
        raise ValueError("Expected the complete ordered nonnegative heater profile ending at an integer ambient tick")
    H=int(p[-1,0])
    t=np.arange(H+_LOOK+1)
    slope=np.r_[np.diff(p[:,1])/np.diff(p[:,0]),0.]
    ix=np.searchsorted(p[:,0],t,side="right")-1
    return SimpleNamespace(H=H,t=t,age=t-p[ix,0],index=ix,knots=p[:,0],
              rise=np.interp(t,p[:,0],p[:,1]),slope=slope,
              jumps=np.diff(slope,prepend=0.),peak=p[:,1].max())


def _response(g,p,r):
    """Analytic unit-source lagged response through the last fixed checkpoint.

    Rows of Y map 36 persistent heater multipliers to a single channel at
    one time. Rows of C map them to the first four shutdown coordinates.
    """
    z=r*g.r
    memory=np.empty((len(p.knots),len(z)))
    memory[0]=p.jumps[0]
    for i,dt in enumerate(np.diff(p.knots),1):
        memory[i]=memory[i-1]*np.exp(-dt*z)+p.jumps[i]
    q=(p.rise[:,None]+(np.exp(-p.age[:,None]*z)*memory[p.index]-
                       p.slope[p.index,None])/z)/g.r
    C=q[p.H,:4,None]*g.sites[:4]
    rows=np.empty((len(p.t),4,g.sites.shape[1]))
    for c,a in enumerate(g.alpha):
        x=q@(g.obs[c,:,None]*g.sites)
        rows[:,c]=lfilter([1-a],[1.,-a],x,axis=0)
    return C,rows.reshape(-1,g.sites.shape[1])


def _affine(C0,C1,R0,R1,y,eps):
    """Outer LP variables: 36 unit source deviations and one unit clock."""
    M=.5*(R0+R1)
    V=.5*(R1-R0)
    B=np.column_stack((_BOX*M,V.sum(axis=1)))
    margin=eps+_BOX*np.abs(V).sum(axis=1)
    rhs=y-M.sum(axis=1)
    costs=np.column_stack((_BOX*.5*(C0+C1),.5*(C1-C0).sum(axis=1)))
    costs=np.vstack([costs,np.eye(1,B.shape[1],B.shape[1]-1)])
    return B,rhs,margin,costs


def _propose(B,y,e,targets):
    # A small weighted channel-space projection. The weights select
    # candidate contrasts, never the support claimed for those contrasts.
    se=np.maximum(1.e-6,e)
    A=B/se[:,None]
    mat=A.T@A+np.eye(A.shape[1])
    coef=np.linalg.solve(mat,np.column_stack((targets.T,A.T@(y/se))))
    w=(A@coef[:,:-1]).T/se
    residual=(y-B@coef[:,-1])/se
    return w,residual


def _selected(w,resid,e):
    """Release-only constraint subset. Retain both signs across all probes."""
    n=len(resid)//4
    if n<=40:
        return np.arange(4*n)
    # Divide the time course into 16 bins, including its endpoints.
    a=resid.reshape(n,4)
    selected=[]
    for segment in np.array_split(np.arange(n),16):
        part=a[segment]
        for j in (part.argmin(axis=0),part.argmax(axis=0)):
            selected.extend(4*segment[j]+np.arange(4))
    # Include leverage points even when their current residual is small.
    leverage=np.abs(w*e)
    k=min(6,leverage.shape[1])
    selected.extend(np.argpartition(leverage,-k,axis=1)[:,-k:].ravel())
    return np.unique(selected)


def _dual_proposals(B,y,e,targets,selected):
    """Small deterministic LP dual. Never use a reported optimum as a bound."""
    design=B[selected]/e[selected,None]
    scaled=y[selected]/e[selected]
    G=np.vstack((design,-design))
    d=np.r_[1.+scaled,1.-scaled]
    m=len(selected)
    results=[]
    with warnings.catch_warnings():
        # SciPy forwards this explicit single-thread setting to HiGHS.
        warnings.filterwarnings("ignore",message="Unrecognized options.*",category=OptimizeWarning)
        for j in (4,0,1,2):
            mag=float(np.max(np.abs(targets[j])))
            if mag<=1.e-15:
                continue
            for sign in (1.,-1.):
                sol=linprog(-sign*targets[j]/mag,A_ub=G,b_ub=d,bounds=(-1.,1.),
                            method="highs-ds",options={"threads":1})
                if sol.status==2:
                    return [],True
                if not sol.success:
                    continue
                mult=sol.ineqlin.marginals
                v=sign*mag*(mult[m:]-mult[:m])/e[selected]
                if np.isfinite(v).all():
                    z=np.zeros(len(y))
                    z[selected]=v
                    results.append((j,z))
    return results,False


def _span(B):
    m=B.sum(axis=-1)
    s=_BOX*np.abs(B).sum(axis=-1)
    return m-s,m+s


def _clip(l,h,v0,v1):
    """Keep all fractions x in [l,h] with (1-x)v0+x v1 <= 0."""
    if np.any((v0>0)&(v1>0)):
        return 2.,-1.
    a=(v0>0)&(v1<=0)
    b=(v0<=0)&(v1>0)
    if np.any(a):
        l=max(l,float(np.max(v0[a]/(v0[a]-v1[a])))-1.e-9)
    if np.any(b):
        h=min(h,float(np.min(v0[b]/(v0[b]-v1[b])))+1.e-9)
    return l,h


def _screen(R0,R1,y,e,w):
    # Re-evaluate every candidate on raw source columns. The two endpoints
    # share one unknown source, so subtraction precedes absolute values.
    a0,b0=_span(R0)
    a1,b1=_span(R1)
    l,h=_clip(0.,1.,a0-y-e,a1-y-e)
    l,h=_clip(l,h,y-b0-e,y-b1-e)
    Y=w@y
    E=np.abs(w)@e+2.e-9
    v0=w@R0
    v1=w@R1
    a0,b0=_span(v0)
    a1,b1=_span(v1)
    l,h=_clip(l,h,a0-Y-E,a1-Y-E)
    l,h=_clip(l,h,Y-b0-E,Y-b1-E)
    return l,h,v0,v1,Y,E


def _modes(C0,C1,ce,l,h,W0,W1,Y,E,labels,low,high):
    # A zero weight for each coordinate includes the unconditional source
    # enclosure even if all candidate fitted contrasts are poor.
    use=labels<4
    j=np.r_[np.arange(4),labels[use]]
    y=np.r_[np.zeros(4),Y[use]]
    margin=ce[j]+np.r_[np.zeros(4),E[use]]
    u0,v0=_span(C0[j]-np.vstack((np.zeros_like(C0),W0[use])))
    u1,v1=_span(C1[j]-np.vstack((np.zeros_like(C1),W1[use])))
    lower=y-margin+u0+np.minimum(l*(u1-u0),h*(u1-u0))
    upper=y+margin+v0+np.maximum(l*(v1-v0),h*(v1-v0))
    np.maximum.at(low,j,lower)
    np.minimum.at(high,j,upper)


def _tighten(g,p,T,err,at,l,h,low,high,lp):
    n=4*(p.H+at+1)
    y=T[:p.H+at+1].ravel()
    C0,A0=_response(g,p,l)
    C1,A1=_response(g,p,h)
    R0,R1=A0[:n],A1[:n]
    factor=(h-l)**2*p.peak/8
    ce=g.cpad*factor+3.e-9
    eps=np.tile(err+g.ypad*factor+3.e-9,n//4)
    B,d,e,costs=_affine(C0,C1,R0,R1,y,eps)
    w,residual=_propose(B,d,e,costs)
    labels=np.arange(5)
    if lp:
        selected=_selected(w,residual,e)
        extras,conflict=_dual_proposals(B,d,e,costs,selected)
        if conflict:
            return l,h,True
        if extras:
            labels=np.r_[labels,[j for j,v in extras]]
            w=np.vstack([w]+[v for j,v in extras])
    a,b,V0,V1,Y,E=_screen(R0,R1,y,eps,w)
    if a>b or not np.isfinite(w).all():
        return l,h,True
    _modes(C0,C1,ce,a,b,V0,V1,Y,E,labels,low,high)
    width=h-l
    lo=max(l,l+a*width-1.e-10)
    hi=min(h,l+b*width+1.e-10)
    conflict=bool(lo>hi or np.any(low>high) or not np.isfinite(low+high).all())
    return lo,hi,conflict


def _curve(g,begin,end,l,low,high,peak):
    decay=np.exp(-l*(FIRST+np.arange(begin,end)[:,None])*g.r[:4])
    m=.5*(low+high)*decay
    d=.5*(high-low)*decay
    c=np.zeros((end-begin,6))
    pad=np.zeros((end-begin,3))
    upper=np.zeros(end-begin)
    for j in range(4):
        c+=m[:,j:j+1]*g.W[j]
        pad+=d[:,j:j+1]*g.load[j]
        xyz=np.abs(c@g.A)+np.abs(c)@g.E+pad
        np.maximum(upper,np.einsum("ij,ij->i",xyz,xyz),out=upper)
    return (np.sqrt(upper)+peak*g.tail[begin:end])*(1.+1.e-10)+2.e-7


def predict(g,knots,readings,baseline,error_K=.001,details=False):
    """One bound per wait tick 0..W. Input starts at cold tick 0, not shutdown.

    error_K is a simultaneous absolute bound AFTER cold-baseline subtraction.
    Invalid heating observations disqualify the whole forecast. Invalid waiting
    observations permanently disqualify that and all subsequent ticks.
    """
    p=_profile(knots)
    y,base=np.asarray(readings,float),np.asarray(baseline,float)
    if y.ndim!=2 or y.shape[1]!=4 or base.shape!=(4,) or not 1<=len(y)-p.H<=_END+1:
        raise ValueError("Need tick 0 through the full programme and W=0..1800 seconds")
    err=np.broadcast_to(np.asarray(error_K,float),(4,))
    if not np.isfinite(err).all() or np.any(err<0):
        raise ValueError("Expected a nonnegative simultaneous error in kelvins")
    err=err+1.e-10
    T=y-base
    invalid=(~np.isfinite(T)).any(axis=1)|(T < -err).any(axis=1)|(T>_HI*p.peak+err).any(axis=1)
    invalid[0]|=np.any(np.abs(T[0])>err)
    T[invalid]=0.
    bad=np.maximum.accumulate(invalid)[p.H:].copy()
    N=len(bad)
    mode=np.full(N,np.inf)
    rate_lo=np.full(N,np.nan)
    rate_hi=np.full(N,np.nan)
    low,high=np.full(4,-np.inf),np.full(4,np.inf)
    l,h=_LO,_HI
    for at,end,count in ((0,min(N,_LOOK),3),(_LOOK,N,2)):
        if at>=end or bad[at]:
            break
        conflict=False
        for k in range(count):
            l,h,conflict=_tighten(g,p,T,err,at,l,h,low,high,
                                  lp=(at==_LOOK and k==count-1))
            if conflict:
                bad[at:]=True
                break
        if conflict:
            break
        mode[at:end]=_curve(g,at,end,l,low,high,p.peak)
        rate_lo[at:end],rate_hi[at:end]=l,h
    probe=np.min((T[p.H:]+err)*g.probe,axis=1)
    carry=g.carry[:N]
    guard=carry*np.minimum.accumulate(np.minimum(mode,probe)/carry)
    bad|=~np.isfinite(guard)
    bad=np.maximum.accumulate(bad)
    for x in (mode,probe,guard):
        x[bad]=np.inf
    rate_lo[bad]=np.nan
    rate_hi[bad]=np.nan
    if details:
        return dict(guard=guard,modal=mode,probe=probe,rate_lo=rate_lo,
                    rate_hi=rate_hi,conflict=bad)
    return guard
