"""Evaluator-only search for indistinguishable but unsafe thermal histories.

No controller should receive the hidden clock, source gains or mechanical
floor. No random draws or I/O. HiGHS proposes directions. Each accepted
witness is independently enclosed at every tick on every channel.
"""
from decimal import Decimal
from time import perf_counter
import warnings
import numpy as np
from scipy.signal import lfilter
from scipy.optimize import linprog, OptimizeWarning
from floor16 import _L, _H, _N, _dec, _support, _outer_sqrt

FIRST = 96. + .525/128
LAGS = (1.2,1.9,2.6,3.3)
SLO,SHI = .950000000000001,1.049999999999999
_ONE = Decimal(1)


def _input(m,knots,readings,error_K):
    p,y = np.asarray(knots,float),np.asarray(readings,float)
    if (p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all()
        or p[0,0]!=0 or p[-1,0]>2048 or np.any(np.diff(p[:,0])<=0)
        or not np.all(p[:,0]==np.floor(p[:,0])) or p[0,1]!=0 or p[-1,1]!=0
        or np.any(p[:,1]<0)):
        raise ValueError("expected nonnegative integer-knot heater programme")
    H = int(p[-1,0])
    if (y.ndim!=2 or y.shape[1]!=4 or not H+1<=len(y)<=H+1801
        or not np.isfinite(y).all()):
        raise ValueError("need complete cold-relative four-channel prefix, ticks 0..H+W")
    e = np.broadcast_to(np.asarray(error_K,float),(4,))
    if np.any(e<=0) or not np.isfinite(e).all() or np.any(abs(y[0])>e):
        raise ValueError("check baseline and positive error allowance after subtraction")
    rates,U,D,A,S = (np.asarray(v,float) for v in (m["r"],m["U"],m["D"],m["A"],m["n"].S))
    if (rates.shape!=(40,) or U.shape!=(40,40) or D.shape!=(40,6) or A.shape!=(6,3)
        or S.shape!=(40,) or tuple(m["ids"])!=(0,8,27,35)
        or not all(np.isfinite(v).all() for v in (rates,U,D,A,S))
        or np.any(rates<=0) or np.any(S[:36]<=0) or S[36:].any()):
        raise ValueError("expected the declared 40-mode model")
    return p,y,e,H,len(y)-1-H


def _basis(m,p,n,r):
    """Approximate linear response to each source, for proposing points only."""
    U = m["U"]
    B = U[:36].T*m["n"].S[:36]
    lam = r*m["r"]
    decay = np.exp(-lam)
    integral = -np.expm1(-lam)/lam
    right = (1-integral)/lam
    u = np.interp(np.arange(n),*p.T)
    z = np.zeros((n,len(lam)))
    inc = r*((integral-right)*u[:-1,None]+right*u[1:,None])
    for t in range(1,n):
        z[t] = decay*z[t-1]+inc[t-1]
    response = np.empty((n,4,36))
    for j,(site,tau) in enumerate(zip(m["ids"],LAGS)):
        alpha=np.exp(-1/tau)
        filtered=lfilter([1-alpha],[1,-alpha],z,axis=0)
        response[:,j]=(filtered*U[site])@B
    C = z[int(p[-1,0]),:,None]*B
    return response.reshape(-1,36),C,lam


def _dn(x):
    return np.nextafter(x,-np.inf)


def _up(x):
    return np.nextafter(x,np.inf)


def _mul(lo,hi,positive_lo,positive_hi):
    return (_dn(np.minimum(lo*positive_lo,lo*positive_hi)),
            _up(np.maximum(hi*positive_lo,hi*positive_hi)))


def _map(lo,hi,A):
    """Enclose a signed matrix product using separately rounded operations."""
    out_lo=np.zeros((*lo.shape[:-1],A.shape[1]))
    out_hi=np.zeros_like(out_lo)
    for j,a in enumerate(A):
        x=lo[...,j,None]*a
        z=hi[...,j,None]*a
        out_lo=_dn(out_lo+_dn(np.minimum(x,z)))
        out_hi=_up(out_hi+_up(np.maximum(x,z)))
    return out_lo,out_hi


def _exp_decay(lo,hi):
    """Outward bounds for exp(-x) from 48-digit directed argument bounds."""
    return (_N.next_minus(_N.exp(hi.copy_negate())),
            _N.next_plus(_N.exp(lo.copy_negate())))


def _constants(rates,r,age):
    rows=[]
    for rate in rates:
        lo,hi=_L.multiply(_dec(rate),_dec(r)),_H.multiply(_dec(rate),_dec(r))
        dl,du=_exp_decay(lo,hi)
        hl=_L.divide(_L.subtract(_ONE,du),hi)
        hu=_H.divide(_H.subtract(_ONE,dl),lo)
        b0=_L.divide(_L.subtract(_ONE,hu),hi)
        b1=_H.divide(_H.subtract(_ONE,hl),lo)
        a0,a1=_L.subtract(hl,b1),_H.subtract(hu,b0)
        fl,fu=_exp_decay(_L.multiply(lo,age[0]),_H.multiply(hi,age[1]))
        rows.append((dl,du,a0,a1,b0,b1,fl,fu))
    q=np.asarray(rows,float).T
    q[::2]=np.maximum(0.,_dn(q[::2]))
    q[1::2]=_up(q[1::2])
    if not np.isfinite(q).all() or not (q[2:6]>0).all():
        raise ArithmeticError("uncertain heater weights")
    return q


def _heater(p,n):
    """Outward linear interpolation on the exact integer-second grid."""
    t=np.arange(n)
    j=np.clip(np.searchsorted(p[:,0],t,side="right")-1,0,len(p)-2)
    x=np.maximum(0.,p[j+1,0]-t)*p[j,1]
    z=np.maximum(0.,t-p[j,0])*p[j+1,1]
    d=p[j+1,0]-p[j,0]
    lo=_dn(_dn(_dn(x)+_dn(z))/d)
    hi=_up(_up(_up(x)+_up(z))/d)
    return np.maximum(0.,lo),hi


def _enclose(m,p,n,r,source,wait):
    """Independent positive unit-drive recurrence. No LP matrix is reused."""
    H=int(p[-1,0])
    age=(_L.add(Decimal(wait),_dec(FIRST)),_H.add(Decimal(wait),_dec(FIRST)))
    dl,du,l0,l1,b0,b1,fl,fu=_constants(m["r"],r,age)
    ul,uu=_heater(p,n)
    add_lo=_dn(_dn(ul[:-1,None]*l0)+_dn(ul[1:,None]*b0))
    add_hi=_up(_up(uu[:-1,None]*l1)+_up(uu[1:,None]*b1))
    xl=np.zeros((n,40))
    xu=np.zeros_like(xl)
    for j in range(1,n):
        xl[j]=_dn(_dn(xl[j-1]*dl)+add_lo[j-1])
        xu[j]=_up(_up(xu[j-1]*du)+add_hi[j-1])
    np.maximum(xl,0.,out=xl)
    S=m["n"].S[:36]
    lo=_dn(_dn(S*source)*r)
    hi=_up(_up(S*source)*r)
    a,b=_map(lo,hi,m["U"][:36])
    zl,zu=_mul(a,b,xl,xu)
    tl,tu=_map(zl,zu,m["U"][list(m["ids"])].T)
    alphas=[]
    for tau in LAGS:
        dt=_dec(tau)
        alphas.append(_exp_decay(_L.divide(_ONE,dt),_H.divide(_ONE,dt)))
    alpha=np.asarray(alphas,float).T
    al,au=_dn(alpha[0]),_up(alpha[1])
    add_lo,add_hi=_mul(tl,tu,_dn(1-au),_up(1-al))
    yl,yu=np.zeros((n,4)),np.zeros((n,4))
    for j in range(1,n):
        before,after=_mul(yl[j-1],yu[j-1],al,au)
        yl[j]=_dn(before+add_lo[j])
        yu[j]=_up(after+add_hi[j])
    # Exactly zero up through the last knot before the first heating segment.
    hot=np.flatnonzero(p[:,1]>0)
    end=int(p[hot[0]-1,0])+1 if len(hot) else n
    yl[:end]=0.
    yu[:end]=0.
    first=_mul(zl[H],zu[H],fl,fu)
    state=_map(*first,m["U"].T)
    group=_map(*state,m["D"])
    return yl,yu,group


def verify(m,knots,readings,rate,source,wait_s,*,error_K=.001):
    """Verify one static source, one clock and one first-exposure witness.

    The wait being ruled out can be earlier than the conditioning prefix.
    The same alternate world must explain the ENTIRE supplied prefix.
    """
    p,y,e,H,W=_input(m,knots,readings,error_K)
    x=np.asarray(source,float)
    if (x.shape!=(36,) or not np.isfinite(x).all() or not SLO<=rate<=SHI or
        np.any(x<SLO) or np.any(x>SHI) or int(wait_s)!=wait_s or not 0<=wait_s<=W):
        raise ValueError("expected one strictly in-box source, clock and wait")
    yl,yu,(lo,hi)=_enclose(m,p,len(y),float(rate),x,int(wait_s))
    if not all(np.isfinite(a).all() for a in (yl,yu,lo,hi)):
        return None
    worst=np.maximum(_up(y-yl),_up(yu-y))
    fixed=(yl==0)&(yu==0)
    worst[fixed]=np.abs(y[fixed])
    if np.any(worst>e):
        return None
    axes=tuple(tuple(_dec(v) for v in axis) for axis in m["A"].T)
    low2,_,signs=_support(tuple(map(_dec,lo)),tuple(map(_dec,hi)),axes,Decimal(".05"))
    if low2<=_ONE:
        return None
    return dict(wait_s=int(wait_s),rate=float(rate),source=x.tolist(),
                mechanical_signs=signs,first_s=FIRST,
                witness_lower_nm=_outer_sqrt(low2,False),
                max_abs_error_K=float(worst.max()),min_slack_K=float((e-worst).min()),
                prefix_end_s=int(H+W),constraints=int(y.size))


def _rows(residual,p):
    # Extremes of each normalized error direction, plus spaced and knot rows.
    a=residual.reshape(-1,4)
    k=min(10,len(a))
    rows=[4*np.linspace(0,len(a)-1,min(len(a),20),dtype=int)[:,None]+np.arange(4),
          4*p[:,0].astype(int)[:,None]+np.arange(4)]
    for signs in (-1,1):
        rows.append(4*np.argpartition(signs*a,k-1,axis=0)[:k]+np.arange(4))
    return np.unique(np.concatenate(rows).ravel())


def _lp(F,y,e,indices,objective,time_s):
    """Thin LP for proposals only. Never admit a point based on this status."""
    M=F[indices]
    scale=e[indices]
    z=(y[indices]-M.sum(axis=1))/scale
    lhs=.05*M/scale[:,None]
    room=np.where(np.max(abs(M),axis=1)>0,1.-np.minimum(2.e-10/scale,.05),1.)
    limit=(SHI-1.)/.05
    with warnings.catch_warnings():
        # SciPy transparently forwards these two documented HiGHS options.
        # Suppress that notice alone. An actual unsupported option is fatal.
        warnings.simplefilter("error",OptimizeWarning)
        warnings.filterwarnings("ignore",message=r"Unrecognized options detected: .*These will be passed to HiGHS verbatim.*",
                                category=OptimizeWarning)
        fit=linprog(-objective/max(1.e-16,float(abs(objective).max())),
                     A_ub=np.concatenate((lhs,-lhs)),b_ub=np.r_[room+z,room-z],
                     bounds=(-limit,limit),method="highs-ds",
                     options=dict(threads=1,parallel=False,maxiter=1200,time_limit=float(time_s),
                                  primal_feasibility_tolerance=1.e-9,dual_feasibility_tolerance=1.e-9))
    if not fit.success or fit.x is None or not np.isfinite(fit.x).all():
        return None,int(fit.status)
    return np.clip(1.+.05*fit.x,SLO,SHI),int(fit.status)


def _segment(F,y,e,origin,target):
    """Find the longest feasible step on this ray using every observed tick."""
    residual=y-F@origin
    move=F@(target-origin)
    limit=np.where(np.max(abs(F),axis=1)>0,e-np.minimum(2.e-11,.02*e),e)
    moving=move!=0
    if np.any(abs(residual[~moving])>limit[~moving]) or not moving.any():
        return None
    v=move[moving]
    a=(residual[moving]-limit[moving])/v
    b=(residual[moving]+limit[moving])/v
    left=max(0.,float(np.minimum(a,b).max()))
    right=min(1.,float(np.maximum(a,b).min()))
    if not left<=right:
        return None
    trial=np.clip(origin+(right-1.e-7*(right-left))*(target-origin),SLO,SHI)
    return trial if np.all(abs(y-F@trial)<=e) else None


def _direction(L,A,x):
    g=x@L
    sign=lambda a:np.where(a>=0.,1.,-1.)
    corner=A+.05*abs(A)*np.outer(sign(g),sign(g@A))
    return (L@corner)@(g@corner)


def search(m,knots,y,true_rate,true_source,floor_s,*,error_K=.001,
           max_lp=3,clocks=None,max_verify=2,lp_time_s=.04):
    """Verified lower bound on the earliest all-later restart, evaluator only.

    y[t,c] is the complete cold-relative measurement at t=0..H+W, with
    four columns ordered SW, SE, NW, NE. H is the last heater knot. Pass
    the known-state mechanical floor B as floor_s. clocks optionally lists
    additional scalar clock proposals. The LP/verification caps apply to
    this call as a whole. No accepted counterexample means inconclusive.
    """
    start=perf_counter()
    p,Y,E,H,W=_input(m,knots,y,error_K)
    anchor=np.array(true_source,float,copy=True)
    if (anchor.shape!=(36,) or not np.isfinite(anchor).all() or np.any(anchor<.95)
        or np.any(anchor>1.05) or not .95<=true_rate<=1.05
        or int(floor_s)!=floor_s or not 0<=floor_s<=1801
        or int(max_lp)!=max_lp or not 0<=max_lp<=12 or int(max_verify)!=max_verify
        or not 0<=max_verify<=8 or not 0<lp_time_s<=.25):
        raise ValueError("invalid true source, clock, prior floor or work cap")
    B=int(floor_s)
    result=dict(lower_wait_s=B,gain_s=0,verified=False,witness=None,
                prefix_wait_s=W,lp_calls=0,verify_calls=0,lp_status=[],
                contradicted_release=B>W,lp_seconds=0.,verification_seconds=0.)
    def finish():
        result["wall_seconds"]=float(perf_counter()-start)
        return result
    if B>W or not max_lp or not max_verify:
        return finish()
    candidates=[float(true_rate)]+([] if clocks is None else list(map(float,clocks)))
    if any(not .95<=rate<=1.05 for rate in candidates):
        raise ValueError("all clock proposals must be within the declared box")
    # Keep binary64 endpoints strictly within the mathematical decimal box.
    candidates=list(dict.fromkeys(float(np.clip(r,SLO,SHI)) for r in candidates))[:int(max_lp)]
    anchor=np.clip(anchor,SLO,SHI)
    yflat=Y.ravel()
    e=np.tile(E,len(Y))
    A=m["A"]
    bank=[]
    waits=np.arange(B,W+1)
    for i,rate in enumerate(candidates):
        F,C,lam=_basis(m,p,len(Y),rate)
        times=np.exp(-np.outer(waits+FIRST,lam))
        loads=m["U"].T@m["D"]
        L=(times[0,:,None]*C).T@loads
        objective=_direction(L,A,anchor)
        subset=_rows((yflat-F@anchor)/e,p)
        budget=int(max_lp)-result["lp_calls"]-(len(candidates)-i-1)
        for _ in range(budget):
            tick=perf_counter()
            proposed,status=_lp(F,yflat,e,subset,objective,lp_time_s)
            result["lp_seconds"]+=float(perf_counter()-tick)
            result["lp_calls"]+=1
            result["lp_status"].append(status)
            if proposed is None:
                break
            point=_segment(F,yflat,e,anchor,proposed)
            if point is not None:
                thermal=times@((C@point)[:,None]*loads)
                peak=np.linalg.norm(abs(thermal@A)+.05*(abs(thermal)@abs(A)),axis=1)
                bad=np.flatnonzero(peak>1.+1.e-9)
                if bad.size:
                    j=int(bad[-1])
                    bank.append((int(waits[j]),float(peak[j]),rate,point))
            # The LP is only a suggestion. Add the most violated remaining
            # measurement inequalities and pay for each subsequent solve.
            gaps=(abs(yflat-F@proposed)-e)/e
            if gaps.max()<=0:
                break
            add=np.argsort(-gaps,kind="stable")[:48]
            new=np.union1d(subset,add[gaps[add]>0])
            if len(new)==len(subset):
                break
            subset=new
    for w,_,rate,source in sorted(bank,key=lambda row:(row[0],row[1]),reverse=True):
        if result["verify_calls"]>=max_verify:
            break
        tick=perf_counter()
        record=verify(m,p,Y,rate,source,w,error_K=E)
        result["verification_seconds"]+=float(perf_counter()-tick)
        result["verify_calls"]+=1
        if record is not None:
            result.update(lower_wait_s=w+1,gain_s=w+1-B,verified=True,
                          witness=record,contradicted_release=w>=W)
            break
    return finish()
