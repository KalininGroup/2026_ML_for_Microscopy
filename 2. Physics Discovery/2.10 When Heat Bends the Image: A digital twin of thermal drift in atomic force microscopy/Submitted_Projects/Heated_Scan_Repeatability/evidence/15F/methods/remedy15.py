"""Joint marker displacement and rate uncertainty for a released AFM prefix.

Use the same thermal modes, signed bend/creep bank, shared survey, calibrated
plane and observed XYZ/rate covariance as hybrid.update. Only the additive
marker error model changes. No assessment labels, I/O, training or simulation.
"""
from functools import lru_cache
import numpy as np
import hybrid
import posterior
from process import interp
from slope import PLANE_EDGE_SD


KERNEL_METHODS = ("integrated", "uncoupled", "broad_z")
METHODS = (*KERNEL_METHODS, "xy_only")
START, STOP = 96., 264.            # public scan interval, seconds
SPEED_SD = .10                     # nm/s, zero-mean Gaussian initial speed
DIFFUSION = .02**2 / 60.           # velocity increment variance per second
BOUNDED_SD, LENGTH = .60, 6.       # nm and seconds for returning motion
BROAD_SD, BAD_PROB = 4., .25       # simple, independent contamination control
HISTORIC, ACCUMULATE, RETURN = .50, .25, .25


def _kernel(x, y):
    """Covariance between displacement at nonnegative ages x and y.

    One process integrates an initial velocity plus Brownian velocity noise.
    The other subtracts the initial value of a stationary smooth trajectory.
    Both have displacement exactly zero before their onset.
    """
    m = np.minimum(x,y)
    drift = SPEED_SD**2*x*y + DIFFUSION*m*m*(3*np.maximum(x,y)-m)/6.
    delta = lambda u: -np.expm1(-.5*(u/LENGTH)**2)
    returning = BOUNDED_SD**2*(delta(x)+delta(y)-delta(x-y))
    return drift, returning


@lru_cache(maxsize=64)
def _calendar(centers, knots):
    """Cache only schedule geometry. Integrate over possible onsets.

    Six Gauss-Legendre points per unobserved gap, two on each observed
    marker support, and exact remaining mass for no effect on this prefix.
    """
    nodes, mass = [], []
    previous = START
    for t in knots[1:]:
        if not previous < t[0] < t[-1] < STOP:
            raise ValueError("expected disjoint paid marker supports")
        for a,b,k in ((previous,t[0],6),(t[0],t[-1],2)):
            z, w = np.polynomial.legendre.leggauss(k)
            nodes.extend(.5*((b-a)*z+(a+b)))
            mass.extend(.5*(b-a)*w/(STOP-START))
        previous = t[-1]
    future = (STOP-previous)/(STOP-START)
    times = np.concatenate([np.asarray(centers,float), *[np.asarray(k,float) for k in knots]])
    age = np.maximum(times[None,:]-np.asarray(nodes)[:,None],0.)
    drift, returning = _kernel(age[:,:,None],age[:,None,:])
    for k in (drift,returning):
        k.setflags(write=False)
    return tuple(mass),future,drift,returning


def _motion(centers, rates, coupled=True):
    """Project the motion onto measured levels and actual rate contrasts.

    The clock is cacheable, but rate weights depend on the profile fit and
    must be taken from these specific measured pixels on every call.
    """
    knots = tuple(tuple(float(u) for u in r.ticks) for r in rates)
    mass,future,drift,returning = _calendar(tuple(map(float,centers)),knots)
    n = len(centers)
    W = np.zeros((2*n,drift.shape[-1]))
    W[:n,:n] = np.eye(n)
    j = n
    for i,r in enumerate(rates):
        k = j+len(r.weights)
        W[n+i,j:k] = r.weights
        j = k
    def project(K):
        cov = (W@K)@W.T
        cov = .5*(cov+cov.swapaxes(1,2))
        if not coupled:
            cov[:,:n,n:] = 0.
            cov[:,n:,:n] = 0.
        return cov
    return mass,future,project(drift),project(returning)


def _models(method, centers, ordinal, rates):
    """Add covariance only in Z and rate. All lateral observations survive."""
    n = len(centers)
    base = hybrid._models("hybrid",ordinal)
    parts,labels = [],[]
    def add(label,weight,extra):
        parts.append((float(weight),extra))
        labels.append(label)
    if method == "legacy":
        return base,("quiet","reversing_rate","independent_rate")
    if method == "broad_z":
        # Every return independently has a chance of a large unknown Z offset
        # and an unrelated bad speed. Same observed time and XYZ information.
        for mask in range(1 << (n-1)):
            active = np.array([0]+[(mask >> k)&1 for k in range(n-1)])
            count = int(active.sum())
            prior = BAD_PROB**count*(1.-BAD_PROB)**(n-1-count)
            for w,c in base:
                b = np.diag(np.r_[BROAD_SD**2*active,SPEED_SD**2*active])
                b[n:,n:] += c
                add("broad" if mask else "historical",prior*w,b)
        return parts,labels
    if method not in ("integrated","uncoupled"):
        raise ValueError("unknown marker model")
    w,future,drift,returning = _motion(centers,rates,method=="integrated")
    for i,(prior,cov) in enumerate(base):
        extra = np.zeros((2*n,2*n))
        extra[n:,n:] = cov
        weight = HISTORIC*prior + (0. if i else (ACCUMULATE+RETURN)*future)
        add(("quiet_or_future","reversing_rate","independent_rate")[i],weight,extra)
    for j,weight in enumerate(w):
        add("drift",weight*ACCUMULATE,drift[j])
        add("return",weight*RETURN,returning[j])
    return parts,labels


def _system(bundle, centers, positions, now, ordinal, rates):
    """Same sufficient statistics and likelihood terms as the signed hybrid."""
    mu,F,(curves,lp),old = bundle
    t = np.asarray(centers,float)
    z = np.asarray(positions,float)
    n = len(t)
    order = np.asarray(ordinal)
    if (old or n not in (2,3) or len(rates)!=n or z.shape!=(n,3)
            or not np.array_equal(order,np.arange(n)) or not t[0]<START<t[1]
            or np.any(np.diff(t)<=0) or not np.isfinite(t).all() or not np.isfinite(z).all()
            or np.ceil(t[-1])>=now[0]):
        raise ValueError("incomplete or future marker prefix")
    p = 3*n
    J = np.empty((p+n,F.shape[-1]))
    J[:p] = interp(F,t).reshape(p,-1)
    delta = np.empty(p+n)
    delta[:p] = (z-interp(mu,t)).ravel()
    V = np.zeros((p+n,p+n))
    V[:p,:p] = np.kron(np.eye(n)+1.,np.diag(np.array([1.8,1.8,.215])**2))
    V[2:p:3,2:p:3] += .21**2
    plane = np.zeros((p+n,2))
    selector = np.r_[np.arange(2,p,3),np.arange(p,p+n)]
    D = np.zeros((2*n,*lp.shape))
    D[:n] = interp(curves.T,t)[:,:,None]+order[:,None,None]*posterior.WIDE_CREEP
    for i,r in enumerate(rates):
        if (r is None or abs(r.center-t[i])>1.e-8 or r.release>now[0]
                or not len(r.ticks) or r.ticks[-1]>=now[0] or r.ticks[-1]>=r.release
                or np.any(np.diff(r.ticks)<=0) or not np.isfinite(r.weights).all()
                or r.weights.shape!=r.ticks.shape or abs(r.weights.sum())>1.e-6
                or abs(r.weights@r.ticks-1.)>1.e-6 or not np.isfinite(r.value)):
            raise ValueError("expected released unit-response marker rates")
        u,w = r.ticks,r.weights
        row,xyz = p+i,slice(3*i,3*i+3)
        J[row] = w@F[u,2]
        delta[row] = r.value-w@mu[u,2]
        plane[xyz] = r.plane[:3]
        plane[row] = r.plane[3]
        V[row,row] = r.variance
        V[xyz,row] = V[row,xyz] = r.xyz_cross
        D[n+i] = (curves[:,u]@w)[:,None]
    V += J@J.T + PLANE_EDGE_SD**2*(plane@plane.T)
    return J,V,delta,selector,D.reshape(2*n,-1),hybrid._prior(lp)


def update(bundle, centers, positions, now, ordinal, slopes,
           method="integrated", report=None):
    """Posterior stage forecast. Do not add inferred marker motion to it."""
    ticks = np.asarray(now)
    if (ticks.ndim!=1 or not len(ticks) or ticks.dtype.kind not in "iu"
            or ticks[0]<START or ticks[-1]>=STOP or np.any(np.diff(ticks)<=0)):
        raise ValueError("invalid forecast ticks")
    J,V,delta,sel,A,lp = _system(bundle,centers,positions,ticks,ordinal,slopes)
    if method == "xy_only":
        # Restrict the observation likelihood itself. Warm XYZ and warm rate
        # remain; later values carry only X and Y. Never insert a fake zero.
        n = len(centers)
        keep = np.array([i for i in range(3*n) if i%3 != 2 or i==2]+[3*n])
        J,V,delta = J[keep],V[np.ix_(keep,keep)],delta[keep]
        sel = np.array([2,len(keep)-1])
        A = A[[0,n]]
        models = hybrid._models("hybrid",[0])
        labels = ("quiet","reversing_rate","independent_rate")
    else:
        models,labels = _models(method,centers,ordinal,slopes)
    if method not in ("legacy","xy_only"):
        # hybrid._combine adds each extra covariance at the trailing block.
        # Expand to the full observation vector so nonadjacent Z rows are
        # aligned with the correct rate rows. Preserve all cross-covariances.
        expanded = np.zeros((len(models),len(V),len(V)))
        expanded[:,sel[:,None],sel[None,:]] = np.stack([e for _,e in models])
        models = [(m,mat) for (m,_),mat in zip(models,expanded)]
    residual,mass,model_mass = hybrid._combine(V,delta,sel,A,lp,models)
    mu,F,(curves,_),_ = bundle
    prediction = mu[ticks]+F[ticks]@(J.T@residual)
    prediction[:,2] += mass.sum(1)@curves[:,ticks]
    if report is not None:
        contribution = (delta - V@residual)[sel] - A@mass.ravel()
        n = len(sel)//2
        report.update(components=len(models),
                      motion_mass={k:float(sum(a for a,b in zip(model_mass,labels) if b==k))
                                   for k in dict.fromkeys(labels)},
                      marker_displacement_nm=contribution[:n].tolist(),
                      marker_rate_nm_s=contribution[n:].tolist(),
                      positive_bend_probability=float(mass[curves[:,-1]>0.].sum()))
    return prediction
