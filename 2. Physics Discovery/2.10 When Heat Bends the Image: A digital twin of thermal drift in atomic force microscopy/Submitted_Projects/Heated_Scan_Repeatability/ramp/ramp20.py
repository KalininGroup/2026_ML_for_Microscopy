"""Cold start, first 20 seconds of a 0.5 K/s ramp. Temperatures in K.

prepare(m) uses nominal constants only. predict consumes measured rises above
the cold baseline in SW, SE, NW, NE order. It cannot authorize a restart.
A returned tick of 21 means no contradiction on the supplied prefix.
"""
from types import SimpleNamespace
import warnings
import numpy as np

T = 20
IDS = (0,8,27,35)
TAU = (1.2,1.9,2.6,3.3)
ALPHA = np.exp(-1./np.array(TAU))
LOSSES = (.1,.25,.5)
PAD = 1.e-8


def _lag(z):
    """[rate,time,corner,feature], cold at t=0, supplied ticks t=1..20."""
    a = ALPHA[:,None]
    z[:,0] *= 1.-a
    for j in range(1,T):
        z[:,j] = a*z[:,j-1]+(1.-a)*z[:,j]
    return z


def _response(lam,U,S,rates):
    # Modal ramp coefficient = (t - (1-exp(-r lambda t))/(r lambda))/(2 lambda)
    t = np.arange(1,T+1,dtype=float)[None,:,None]
    x = np.asarray(rates)[:,None,None]*lam*t
    f = .5*t/lam*(1.+np.expm1(-x)/x)
    corner = U[list(IDS)]
    sites = U[:36].T*S[:36]
    z = _lag((f[:,:,None,:]*corner)@sites)
    # |f''| <= (1/2lambda^2) min((lambda t)^3/3, 2/.95^3).
    curv = .5/lam**2*np.minimum((lam*t)**3/3.,2./.95**3)
    radius = _lag((curv[:,:,None,:]*abs(corner))@abs(sites))
    return z.reshape(len(rates),4*T,36),radius.reshape(4*T,36)


def _targets(net):
    """Hypothetical directions, all four locations × all three losses.

    No observed inputs or row-specific truth. Modify physical contact in
    BOTH source and sink. Only the quality of LP proposals depends on this.
    """
    inv = 1./np.sqrt(net.C)
    targets=[]
    for corner in IDS:
        for loss in LOSSES:
            s = net.S.copy()
            H = net.H.copy()
            H[corner,corner] -= loss*s[corner]
            s[corner] *= 1.-loss
            lam,V = np.linalg.eigh(H*inv[:,None]*inv[None,:])
            A,_ = _response(lam,V*inv[:,None],s,[1.])
            targets.append(A[0].sum(axis=-1))
    return np.array(targets)


def _proposals(net,center,rate_direction):
    """Search separate signed combinations. Never trust a solver verdict."""
    from scipy.optimize import linprog, OptimizeWarning
    targets = _targets(net)
    W = np.zeros((T,len(targets),4*T))
    solved = 0
    for t in range(1,T+1):
        n = 4*t
        A = center[:n]
        mean = A.sum(axis=1)
        # Fit A g + eta*d to a contact-loss template in max norm. A free
        # common clock direction d encourages contrasts rather than picking
        # only the coldest reading. The approximation only proposes weights.
        design = np.column_stack((A,rate_direction[:n]))
        eye = np.ones((2*n,1))
        M = np.hstack((np.vstack((design,-design)), -eye))
        obj = np.r_[np.zeros(37),1.]
        for i,row in enumerate(targets):
            y = row[:n]
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore",message="Unrecognized options.*",
                                        category=OptimizeWarning)
                result = linprog(obj, A_ub=M, b_ub=np.r_[y,-y],
                                 bounds=[(.95,1.05)]*36+[(None,None),(0.,None)],
                                 method="highs-ds",options={"threads":1})
            w = y-mean
            if result.success:
                dual = result.ineqlin.marginals
                v = dual[:n]-dual[n:]
                if np.isfinite(v).all() and np.abs(v).sum()>1.e-9:
                    w=v
                    solved+=1
            # A zero or fallback weight is harmless. All supports are checked
            # again for the actual box and all clock intervals below.
            W[t-1,i,:n] = w/max(np.abs(w).sum(),1.e-20)
    return W.reshape(-1,4*T),solved


def _pack(A,R,W):
    """Independent endpoint support; gamma is the SAME across all channels."""
    n = len(A)-1
    if W is None:
        d = A
        err = R.sum(axis=1)
        # Entrywise monotonicity during a rising ramp.
        outer_lo = .95*A[:-1].sum(axis=-1)
        outer_hi = 1.05*A[1:].sum(axis=-1)
    else:
        d = W@A
        err = abs(W)@R.sum(axis=1)
        # Independent monotone-row bound also applies to signed sums.
        pos,neg = np.maximum(W,0.),np.minimum(W,0.)
        a = pos@A[:-1]+neg@A[1:]
        b = pos@A[1:]+neg@A[:-1]
        outer_lo = a.sum(axis=-1)-.05*abs(a).sum(axis=-1)
        outer_hi = b.sum(axis=-1)+.05*abs(b).sum(axis=-1)
    center = d.sum(axis=-1)
    delta = .05*abs(d).sum(axis=-1)
    low,high = center-delta,center+delta
    # Whole interval remainder for every source in the box.
    rem = 1.05*err
    return SimpleNamespace(lo=outer_lo,hi=outer_hi,base_lo=low[:-1]-rem,
                           base_hi=high[:-1]+rem,sl=np.diff(low,axis=0),
                           sh=np.diff(high,axis=0),bins=n,
                           count=len(err)//T)


def prepare(m, bins=8, lp=True):
    """Prepare public model tables once, outside case-time inference."""
    net = m["n"]
    lam,U = (np.asarray(m[k],float) for k in ("r","U"))
    if (tuple(m["ids"])!=IDS or lam.shape!=(40,) or U.shape!=(40,40)
            or not np.isfinite(lam).all() or not np.isfinite(U).all()
            or min(lam)<=0 or not np.all(net.S[:36]>0) or np.any(net.S[36:])
            or int(bins)!=bins or not 1<=bins<=64):
        raise ValueError("Expected nominal 40-node/36-source apparatus and 1..64 bins")
    rates = np.linspace(.95,1.05,int(bins)+1)
    A,R = _response(lam,U,net.S,rates)
    if not np.isfinite(A).all() or np.min(A)<-PAD or np.min(np.diff(A,axis=0))<-PAD:
        raise ValueError("Nonpositive or nonmonotone rising-ramp response")
    R *= (np.diff(rates).max()**2/8.)
    point_lo,point_hi = .95*A[0].sum(axis=-1),1.05*A[-1].sum(axis=-1)
    basic = _pack(A,R,None)
    W=contrast=None
    solved=0
    if lp:
        center,_ = _response(lam,U,net.S,[1.])
        W,solved = _proposals(net,center[0],(A[-1]-A[0]).sum(axis=-1))
        contrast = _pack(A,R,W)
    return SimpleNamespace(point_lo=point_lo,point_hi=point_hi,common=basic,
                           signed=contrast,W=W,solved=solved,rates=rates)


def _limits(p,y,e):
    """Return prefix intersections for fractional position within each bin."""
    x = y[:,None,:]
    # theta * sh >= x-e-base_hi, theta * (-sl) >= base_lo-x-e.
    bad = (x>p.hi+e)|(x<p.lo-e)
    lower = np.zeros_like(x+p.lo)
    upper = np.ones_like(lower)
    for slope,value in ((p.sh,x-e-p.base_hi),(-p.sl,p.base_lo-x-e)):
        active = np.abs(slope)>1.e-11
        rhs = value/np.where(active,slope,1.)
        lower = np.maximum(lower,np.where(slope>1.e-11,rhs,0.))
        upper = np.minimum(upper,np.where(slope< -1.e-11,rhs,1.))
        bad |= (~active)&(value>1.e-11)
    lower[bad]=2.
    shape = (len(y),p.bins,T,p.count)
    lo = np.maximum.accumulate(lower.reshape(shape).max(axis=-1),axis=-1)
    hi = np.minimum.accumulate(upper.reshape(shape).min(axis=-1),axis=-1)
    return lo,hi


def _chunk(g,y,e,n):
    bad = ~np.isfinite(y).all(axis=-1)
    y = np.where(np.isfinite(y),y,0.).reshape(len(y),-1)
    point = ((y<g.point_lo-e)|(y>g.point_hi+e)).reshape(-1,T,4).any(axis=-1)|bad
    lo,hi = _limits(g.common,y,e)
    common = point | np.all(lo>hi+1.e-8,axis=1)
    signed = common
    if g.signed is not None:
        a,b = _limits(g.signed,y@g.W.T,e)
        signed = common | np.all(np.maximum(lo,a)>np.minimum(hi,b)+1.e-8,axis=1)
    return np.stack([np.where(z[:,:n],np.arange(1,n+1),T+1).min(axis=1)
                     for z in (point,common,signed)],axis=1)


def predict(g, readings, error_K=.001):
    """Return point, common, signed first alarms. Accept (...,n,4), n=1..20.

    21 means no alarm yet. A nonfinite tick forces refusal at that tick.
    Caller must independently validate the cold baseline, heater ramp and timing.
    """
    y = np.asarray(readings,dtype=float)
    e = float(error_K)
    if (y.ndim<2 or y.shape[-1]!=4 or not 1<=y.shape[-2]<=T or not y.size
            or not np.isfinite(e) or e<0):
        raise ValueError("Expected nonempty (...,1..20,4) rises and absolute error in K")
    shape,n = y.shape[:-2],y.shape[-2]
    flat = y.reshape(-1,n,4)
    if n<T:
        flat = np.pad(flat,((0,0),(0,T-n),(0,0)))
    ans = np.concatenate([_chunk(g,flat[i:i+32],e+PAD,n)
                          for i in range(0,len(flat),32)])
    return {name:(ans[:,k].reshape(shape) if shape else int(ans[0,k]))
            for k,name in enumerate(("point","common","signed"))}
