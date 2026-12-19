"""Causal scan planning and reconstruction. Inputs are measured rows only."""
import numpy as np
from scipy import ndimage as nd

def brackets(seen, rows):
    i=np.searchsorted(seen,rows)
    lo,hi=seen[np.maximum(0,i-1)],seen[np.minimum(i,len(seen)-1)]
    return lo,hi,((rows-lo)/np.maximum(1,hi-lo))[:,None]

def smooth(a):
    return nd.gaussian_filter1d(a,.65,axis=1)

def linear(a,seen):
    out=a.copy()
    rows=np.setdiff1d(np.arange(len(a)),seen)
    l,r,t=brackets(seen,rows)
    out[rows]=(1-t)*a[l]+t*a[r]
    return out

def plan(shape,k,previous=None):
    """Minimum-risk k nonadjacent skips. Cold start uses a centered comb."""
    h=shape[0]
    if not 0<k<=(h-1)//2: raise ValueError("invalid row budget")
    keep=np.ones(h,bool)
    if previous is None:
        keep[((np.arange(k)+.5)*h/k).astype(int)]=False
        return keep
    a,old=previous
    z=linear(a,np.flatnonzero(old))
    # Innovation of each measured row against its neighbors, plus uncertainty
    # of unmeasured lines estimated from differences across the gap.
    residual=z[1:-1]-.5*(z[2:]+z[:-2])
    variance=(z[2:]-z[:-2])**2/4
    cost=np.mean(residual**2+.55*variance,axis=1)
    cost=nd.gaussian_filter1d(np.log(cost+1e-12),2.5)
    cost+=.15*(~old[1:-1])
    # Dynamic programming over prefix length and skip count.
    d=np.full((h,k+1),np.inf)
    d[:,0]=0
    for i,c in enumerate(cost,2):
        d[i,1:]=np.minimum(d[i-1,1:],d[i-2,:-1]+c)
    i,j=h-1,k
    while j:
        if d[i,j]<d[i-1,j]:
            keep[i-1]=False
            i-=2
            j-=1
        else: i-=1
    return keep

def training(a,keep):
    # Training labels are measured centers with measured outer neighbors.
    for step in (1,2,3):
        q=np.flatnonzero(keep[:-2*step]&keep[step:-step]&keep[2*step:])+step
        if len(q)>=5: return q,step
    raise ValueError('Insufficient measured triples')

def features(a,l,r,t):
    b=smooth((1-t)*a[l]+t*a[r])
    patches=np.lib.stride_tricks.sliding_window_view(
        np.pad(np.stack([a[l],a[r]],2),((0,0),(4,4),(0,0)),mode='reflect'),9,axis=1)
    return b,patches.reshape(*b.shape,18)-b[...,None]

def ridge(a,keep,l,r,t,q,step,prev=None):
    # Regularized local linear filter, fit on measured triplets only.
    def design(u,v,f,c):
        b,x=features(a,u,v,f)
        if prev is not None:
            p=prev
            residual=p[c]-((1-f)*p[u]+f*p[v])
            x=np.dstack((x,residual,smooth(residual)))
        return b,x
    m=np.flatnonzero(~keep)
    ref,x=design(q-step,q+step,.5,q)
    base,z=design(l,r,t,m)
    X=x.reshape(-1,x.shape[-1])
    reg=.002*a[keep].var()*(len(X)+6000)+1e-12
    w=np.linalg.solve(X.T@X+reg*np.eye(X.shape[1]),X.T@(a[q]-ref).ravel())
    return base+z@w,ref+x@w

def scale(x,y):
    # Robust local variability from the two measured flanks.
    b=(x+y)/2
    v=nd.uniform_filter1d((x-y)**2/4+2*(b-smooth(b))**2,9,axis=1)
    return np.sqrt(np.maximum(0,v)+.05*np.median(np.abs(v))+1e-16)

def edge(v,l,r,t,q,step,p):
    # Three middle-frame estimators: horizontal smoothing, directional
    # continuation and the last measured frame's high-frequency detail.
    def design(l,r,t,idx):
        a,b=v[l],v[r]
        ref=smooth((1-t)*a+t*b)
        sc=scale(a,b)
        mid=(a+b)/2
        diff=(b-a)/2
        # slope consistency on smoothed flanks
        dx=np.gradient(smooth(mid),axis=1)
        dy=smooth(diff)
        xy,xx,yy=[nd.uniform_filter1d(x,9,axis=1) for x in (dx*dy,dx*dx,dy*dy)]
        shift=np.clip(xy/(np.maximum(xx,0)+.2*sc**2+1e-8),-1.6,1.6)
        coherence=xy**2/(np.maximum(xx,0)*np.maximum(yy,0)+.01*sc**4+1e-8)
        f=[mid-smooth(mid)]
        for x in [smooth(mid),smooth(diff)]:
            pad=np.pad(x,((0,0),(3,3)),mode='reflect')
            for d in [1,2,3]:
                left,right=pad[:,3-d:-3-d],pad[:,3+d:len(x.T)+3+d]
                f.extend([left-x,right-x])
        f.extend([np.gradient(dy,axis=1)*shift,np.gradient(dx,axis=1)*shift**2,
                  np.gradient(dy,axis=1)*shift*coherence])
        if p is not None:
            delta=p[idx]-((1-t)*p[l]+t*p[r])
            # cap temporal disagreements, notably on motion and saturation
            f.extend([np.clip(z,-2*sc,2*sc) for z in [delta,smooth(delta)]])
        return ref,np.stack(f,axis=-1),sc
    b,X,sc=design(q-step,q+step,.5,q)
    z,Z,s=design(l,r,t,np.rint(l+t[:,0]*(r-l)).astype(int))
    y=v[q]-b
    w=1/(sc+np.median(sc)*.4+1e-8)
    A=(X*w[...,None]).reshape(-1,X.shape[-1])
    target=np.clip(y*w,-3,3).ravel()
    beta=np.linalg.solve(A.T@A+np.eye(A.shape[1])*.001*len(A),A.T@target)
    gain=np.where((r-l)[:,None]==2,1,.25)
    return z+gain*np.clip(Z@beta,-s,s),b+np.clip(X@beta,-sc,sc)

def width90(support, errors, query, span):
    """Empirical error quantiles at matched roughness. Clamp outside support."""
    x = support.ravel()
    y = errors.ravel()
    order = np.argsort(x)
    bins = np.array_split(order, min(24, max(1, x.size//400)))
    centers = np.array([np.median(x[b]) for b in bins])
    widths = np.array([np.quantile(y[b],.90) for b in bins])
    # Tie repeated centers instead of extrapolating from a zero denominator.
    centers, group = np.unique(centers, return_inverse=True)
    widths = np.bincount(group, weights=widths)/np.bincount(group)
    return np.clip(np.interp(query, centers, widths), 0, span)

def reconstruct(observed, keep, method, previous=None):
    y = observed.reshape(len(observed),observed.shape[1],-1)
    a = np.zeros((len(keep),*y.shape[1:]),float)
    a[keep] = y
    out = a.copy()
    std = np.zeros_like(a)
    m = np.flatnonzero(~keep)
    l,r,t = brackets(np.flatnonzero(keep),m)
    q,step = training(a,keep)
    support,errors,query = [],[],[]
    for c in range(y.shape[-1]):
        v = a[:,:,c]
        p = None if previous is None else linear(previous[0][:,:,c],np.flatnonzero(previous[1]))
        if method == 'linear':
            pred,cal = (1-t)*v[l]+t*v[r], (v[q-step]+v[q+step])/2
        elif method == 'temporal':
            pred,cal = ridge(v,keep,l,r,t,q,step,p)
        elif method == 'local':
            pred,cal = local(v,keep,l,r,t,q,step,p)
        elif method == 'edge':
            pred,cal = edge(v,l,r,t,q,step,p)
        else:
            raise ValueError(method)
        out[m,:,c] = pred
        support.append(scale(v[q-step],v[q+step]))
        errors.append(abs(cal-v[q]))
        query.append(scale(v[l],v[r]))
    half = width90(np.mean(support,0), np.mean(errors,0), np.mean(query,0), np.ptp(a[keep]))
    std[m] = half[...,None]/1.645
    state = a,keep.copy()
    if observed.ndim == 2: return out[:,:,0],std[:,:,0],state
    return out,std,state

def local(v,keep,l,r,t,q,step,p):
    """Fit separate predictors for quiet, rough and high-contrast flanks.

    Standardize previous-frame detail to the gain of the current frame.
    Equalize feature scales within each regime to avoid global shrinkage
    hiding small but predictive variations on nearly flat surfaces.
    """
    def design(u,w,f,idx):
        a,b = v[u],v[w]
        base = (1-f)*a+f*b
        noise = scale(a,b)
        mid = smooth(base)
        features = [base-mid]
        for x in (base,(b-a)/2):
            pad = np.pad(x,((0,0),(3,3)),mode='reflect')
            for d in (1,2,3):
                features.extend([pad[:,3-d:3-d+x.shape[1]]-x,pad[:,3+d:3+d+x.shape[1]]-x])
        # Opposite shifts along a slanted edge should bring the flanks
        # into agreement. Downweight shifts with large patch mismatch.
        candidates,weights = [],[]
        for d in (-2,-1,0,1,2):
            first = np.pad(a,((0,0),(2,2)),mode='reflect')[:,2+d:2+d+a.shape[1]]
            last = np.pad(b,((0,0),(2,2)),mode='reflect')[:,2-d:2-d+a.shape[1]]
            mismatch = nd.uniform_filter1d((first-last)**2,7,axis=1)
            wgt = 1/(np.maximum(0,mismatch)+noise**2+1e-12)
            candidates.append(wgt*((first+last)/2-base))
            weights.append(wgt)
        features.append(sum(candidates)/sum(weights))
        if p is not None:
            detail = p[idx]-((1-f)*p[u]+f*p[w])
            features.extend((detail,smooth(detail)))
        return base,np.stack(features,-1),noise
    b,X,s = design(q-step,q+step,.5,q)
    z,Z,risk = design(l,r,t,np.flatnonzero(~keep))
    cuts = np.quantile(s,[.5,.9])
    train = np.searchsorted(cuts,s)
    infer = np.searchsorted(cuts,risk)
    out,cal = z.copy(),b.copy()
    for k in range(3):
        fit = train==k
        use = infer==k
        if fit.sum()<200:
            fit = np.ones_like(train,dtype=bool)
        A = X[fit]
        y = (v[q]-b)[fit]
        scales = np.sqrt((A*A).mean(0)+1e-16)
        A /= scales
        beta = np.linalg.solve(A.T@A+np.eye(A.shape[1])*.05*len(A),A.T@y)/scales
        idx = train==k
        cal[idx] += X[idx]@beta
        out[use] += Z[use]@beta
    return out,cal


def anchored(a, seen, reference, policy):
    """Rank the interior midpoints of measured pairs by prior variation."""
    if a.ndim != 3 or len(a)!=len(reference) or seen.shape!=reference.shape or seen.dtype!=bool:
        raise ValueError('incompatible scan history')
    # Only use previous measured rows. Accept a different incoming mask
    # by returning to the regular pattern for one frame.
    if not seen[::2].all() or not np.isfinite(a[seen]).all():
        return reference
    i = np.arange(1, len(a)-1, 2)
    lo, hi = a[i-1].astype(float), a[i+1].astype(float)
    slope = np.mean(((hi-lo)/2)**2, axis=(1,2))
    curvature = np.zeros_like(slope)
    measured = seen[i]
    curvature[measured] = np.mean(
        (a[i[measured]] - ((lo+hi)/2)[measured])**2, axis=(1,2))
    # Impute missing curvature with the average over available neighbors.
    local = nd.gaussian_filter1d(curvature, 2) / np.maximum(
        nd.gaussian_filter1d(measured.astype(float), 2), 1e-10)
    curvature[~measured] = local[~measured]
    risk = slope * .55 + curvature
    if not risk.max():
        return reference
    risk = nd.gaussian_filter1d(np.log(risk + 1e-10*risk.max()), 1.25)
    risk += .15 * ~measured
    if policy == 'hedge':
        # Move away from a fixed skip only when estimated risk falls
        # by at least a factor two. Avoid isolated texture-dependent swaps.
        risk += np.log(2) * reference[i]
    keep = np.ones_like(reference)
    keep[i[np.argsort(risk,kind='stable')[:len(a)//4]]] = False
    return keep
