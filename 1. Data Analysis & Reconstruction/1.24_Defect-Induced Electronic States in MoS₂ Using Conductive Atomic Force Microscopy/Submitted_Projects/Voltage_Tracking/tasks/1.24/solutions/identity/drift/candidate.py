"""Spatially recurring features in paired current maps.

A column means a positional association, never a claim of physical identity.
No pixel interpolation in time. 'analyze' exposes support and gaps for audit.
"""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree


def _blur(x, s):
    return cv2.GaussianBlur(x, (0, 0), s)


def _scale(x):
    return float(np.median(np.abs(x[8:-8, 8:-8]))) * 1.4826


def _refine(d, y, x):
    # Local quadratic. Retain the grid peak for a saddle or ill-defined maximum.
    a = d[y-1:y+2, x-1:x+2].astype(float)
    g = (a[2,1]-a[0,1])/2, (a[1,2]-a[1,0])/2
    yy = 2*a[1,1]-a[0,1]-a[2,1]
    xx = 2*a[1,1]-a[1,0]-a[1,2]
    xy = (a[0,2]+a[2,0]-a[0,0]-a[2,2])/4
    det = yy*xx-xy*xy
    if det <= 0:
        return np.array([y, x], float)
    offset = np.array([xx*g[0]-xy*g[1], yy*g[1]-xy*g[0]])/det
    return np.array([y, x])+np.clip(offset, -.75, .75)


def _detect(image):
    x = image - np.median(image, axis=0)
    x -= np.median(x, axis=1)[:,None]
    fine, core, large = (_blur(x, s) for s in (1.1, 2.7, 8))
    d = core-large
    scale = max(_scale(d), float(np.max(abs(d)))*1e-5, 1e-15)
    z = abs(d)/scale
    peaks = np.argwhere((z == cv2.dilate(z, np.ones((13,13), np.uint8))) & (z >= 3.7))
    bg = fine-_blur(x, 4)
    bg = np.clip(bg/max(_scale(bg), 1e-15), -3, 3)
    # Mask all potential spots, including rejected ones, before image registration.
    bg[cv2.dilate((z>=3.7).astype(np.uint8),
                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33,33)))>0] = 0
    angles = np.arange(16)*np.pi/8
    dy, dx = np.rint(10*np.array([np.sin(angles), np.cos(angles)])).astype(int)
    props = []
    for y,h in peaks:
        if min(y,h,255-y,255-h) < 10:
            continue
        # Reject lines, narrow spikes and the opposite-polarity halo of a spot.
        radial = (core[y,h]-core[y+dy,h+dx])/d[y,h]
        width = (fine[y,h]-large[y,h])/d[y,h]
        if np.percentile(radial, 15) < .35 or not .63 < width < 2.5:
            continue
        pos = _refine(d, y, h)
        props.append((pos,float(z[y,h]),int(np.sign(d[y,h])),float(width)))
    return props, bg


# The central 48x48 sources have separate 84x84 search windows.
# Three off-diagonal tiles are reserved for checking, never peak fitting.
_TILES = [(2+84*i, 2+84*j) for i in range(3) for j in range(3)]
_TEST = [1,5,6]
_FIT = [i for i in range(9) if i not in _TEST]


def _pairs(n):
    for lag in (1,2,3,5,8,13,21,34,55,89,144):
        for i in range(n-lag):
            yield i,i+lag


def _corr(a,b,tiles):
    out=[]
    for k in tiles:
        y,x = _TILES[k]
        f = a[y+18:y+66,x+18:x+66]
        g = b[y:y+84,x:x+84]
        if np.count_nonzero(f)<f.size*.4 or np.count_nonzero(g)<g.size*.4:
            continue
        out.append(cv2.matchTemplate(g,f,cv2.TM_CCORR_NORMED))
    return np.asarray(out)


def _peak(cc):
    y,x = np.unravel_index(abs(cc).argmax(),cc.shape)
    sign = 1 if cc[y,x]>=0 else -1
    yy,xx=np.ogrid[:37,:37]
    bg = cc[(y-yy)**2+(x-xx)**2>25]
    strength = float(abs(cc[y,x]))
    prom = (strength-abs(float(np.median(bg))))/max(float(np.std(bg)),.001)
    inside = min(y,x,36-y,36-x)>0
    p = _refine(sign*cc,y,x) if inside else np.array([y,x])
    return p-18,sign,strength,prom,inside


def _edge(a,b,i,j):
    maps = _corr(a,b,_FIT)
    if len(maps)<5:
        return None
    d,s,c,z,inside = _peak(maps.mean(0))
    y,x = np.rint(d).astype(int)+18
    votes = int((s*maps[:,y,x]>.055).sum())
    if not (inside and c>.09 and z>4.5 and votes>=5):
        return None
    check = _corr(a,b,_TEST)
    if len(check)<2:
        return None
    h,hs,_,_,ok = _peak(check.mean(0))
    gap = float(np.linalg.norm(h-d))
    agreement = s*check[:,y,x]
    passed = (ok and hs==s and gap<=2.25 and agreement.mean()>.09
              and (agreement>.055).sum()>=2)
    return dict(i=i,j=j,move=d,sign=s,cc=c,prom=z,votes=votes,
                check=float(agreement.mean()),gap=gap,checked=bool(passed),
                sigma=max(.18,gap/2,1.5/z),loops=0,closed=0,used=False)


def _cycles(edges):
    # Independent two-edge paths must predict both translation and polarity.
    adj={}
    for e in edges:
        i,j,d,s=e['i'],e['j'],e['move'],e['sign']
        adj.setdefault(i,{})[j]=(d,s)
        adj.setdefault(j,{})[i]=(-d,s)
    keep=[]
    for e in edges:
        i,j=e['i'],e['j']
        common=adj[i].keys() & adj[j].keys()
        good=0
        for k in common:
            a,r=adj[i][k]
            b,s=adj[j][k]
            good+=int(r*s==e['sign'] and np.linalg.norm(a-b-e['move'])<=1.75)
        e['loops'],e['closed']=len(common),good
        if good and 2*good>=len(common):
            keep.append(e)
    return keep


def _fit_graph(n,edges):
    # Gauge each component to zero mean. IRLS downweights large vector residuals.
    from scipy.sparse.csgraph import connected_components
    i,j = np.array([(e['i'],e['j']) for e in edges]).T
    g = coo_matrix((np.ones(len(i)),(i,j)),shape=(n,n))
    _,groups = connected_components(g,directed=False)
    obs = np.array([e['move'] for e in edges])
    sigma = np.array([e['sigma'] for e in edges])
    residual = np.zeros(len(edges))
    for _ in range(6):
        w = np.minimum(1,1.5*sigma/np.maximum(residual,1e-8))/sigma**2
        lap = np.zeros((n,n))
        rhs = np.zeros((n,2))
        for a,b,v in ((i,j,-1),(j,i,1)):
            np.add.at(lap,(a,a),w)
            np.add.at(lap,(a,b),-w)
            np.add.at(rhs,a,v*w[:,None]*obs)
        cov = np.linalg.pinv(lap,hermitian=True)
        pos = cov @ rhs
        residual = np.linalg.norm(pos[j]-pos[i]-obs,axis=1)
    # Formal one-axis relative standard error, inflated by lack of fit.
    for k in np.unique(groups):
        idx = groups[i]==k
        dof = idx.sum()-np.sum(groups==k)+1
        if dof>0:
            cov[np.ix_(groups==k,groups==k)] *= max(1.,np.sum(w[idx]*residual[idx]**2)/(2*dof))
    return pos,groups,cov,residual


def solve(n,edges):
    active=[e for e in edges if e['checked']]
    while active:
        kept=_cycles(active)
        if len(kept)!=len(active):
            active=kept
            continue
        pos,comp,cov,res=_fit_graph(n,active)
        for e,r in zip(active,res):
            e['residual']=float(r)
        kept=[e for e in active if e['residual']<=1.5]
        if len(kept)==len(active):
            se=np.sqrt(np.maximum(0,np.diag(cov)[:,None]+np.diag(cov)-2*cov))
            # Shared images correlate edge errors. Inflate formal SE with
            # a frame-level term from the local median held-tile disagreement.
            floor=np.zeros(n)
            for k in np.unique([e[j] for e in active for j in ('i','j')]):
                floor[k]=np.median([e['gap'] for e in active if k in (e['i'],e['j'])])/4
            se=np.sqrt(se**2+floor[:,None]**2+floor[None,:]**2)
            np.fill_diagonal(se,0.)
            se[comp[:,None]!=comp]=np.inf
            # A weakly constrained node cannot propagate motion to tracking.
            for k in np.unique(comp):
                group=np.where(comp==k)[0]
                if len(group)<3 or se[np.ix_(group,group)].max()>1.25:
                    comp[group]=n+group
                    pos[group]=0
            se[comp[:,None]!=comp]=np.inf
            for e in kept:
                e['used']=bool(comp[e['i']]==comp[e['j']])
            return pos,comp,se
        active=kept
    return np.zeros((n,2)),np.arange(n),np.full((n,n),np.inf)


def register(backgrounds):
    edges=[]
    for i,j in _pairs(len(backgrounds)):
        e=_edge(backgrounds[i],backgrounds[j],i,j)
        if e is not None:
            edges.append(e)
    return (*solve(len(backgrounds),edges),edges)


def _separate_texture(data, proposals, shifts, component):
    # Build one texture per supported component, including nonadjacent scans.
    # This never inserts a detection into a missing frame.
    for group in np.unique(component):
        frames=np.flatnonzero(component==group)
        if len(frames)<6:
            continue
        def translate(a,v):
            mat = np.array([[1.,0.,v[1]],[0.,1.,v[0]]])
            return cv2.warpAffine(a,mat,(256,256))
        total = np.zeros((256,256),np.float32)
        count = np.zeros_like(total)
        offsets = shifts[frames] - np.median(shifts[frames],axis=0)
        clean = []
        for image,off in zip(data[frames],offsets):
            x = image-np.median(image,axis=0)
            x -= np.median(x,axis=1)[:,None]
            x /= max(_scale(_blur(x,1.1)-_blur(x,4)),1e-12)
            clean.append(x)
            total += translate(x,-off)
            count += translate(np.ones_like(x),-off)
        texture = total/np.maximum(count,1)
        for t,x,off in zip(frames,clean,offsets):
            residual = x-translate(texture,off)
            strong, _ = _detect(residual)
            raw = _blur(x,2.7)-_blur(x,8)
            raw /= max(_scale(raw),1e-12)
            support = translate(count,off)
            # Low-contrast maxima in a registered, persistent texture recur
            # by construction. Require strong native or residual evidence.
            proposals[t]=[a for a in proposals[t] if a[1]>=5.7]
            for p,z,s,w in strong:
                y,h = np.rint(p).astype(int)
                if z<6 or raw[y,h]*s<2 or support[y,h] < 5:
                    continue
                near = [a for a in proposals[t] if np.linalg.norm(a[0]-p)<7.5]
                if not near or all(a[2]==s and a[1]<z for a in near):
                    proposals[t] = [a for a in proposals[t] if np.linalg.norm(a[0]-p)>=7.5]
                    proposals[t].append((p,z,s,w))


def _pair(t, a, b, shifts, comp):
    delta=shifts[t+1]-shifts[t] if comp[t+1]==comp[t] else 0.
    # Optional one-to-one pairing with dummy columns for absent counterparts.
    cost = np.full((len(a),len(b)+len(a)), 1.)
    for i,(p,z,s,w) in enumerate(a):
        for j,(q,u,r,v) in enumerate(b):
            if s != r:
                continue
            dist = np.linalg.norm(q-p-delta)
            cost[i,j] = (dist/5.4)**2 + .08*abs(w-v)
    used = set()
    for i,j in zip(*linear_sum_assignment(cost)):
        if cost[i,j] < 1:
            row = cost[i]
            col = cost[:,j]
            runner = min(np.min(np.delete(row,j),initial=1.),
                         np.min(np.delete(col,i),initial=1.))
            used.add(j)
            if runner < 1 and runner-cost[i,j] < .24:
                continue
            if min(a[i][1],b[j][1]) >= 4 or max(a[i][1],b[j][1]) >= 5.5:
                yield [(t,a[i]), (t+1,b[j])]
        elif a[i][1] >= 5.3:
            yield [(t,a[i])]
    for j,item in enumerate(b):
        if j not in used and item[1] >= 5.3:
            yield [(t+1,item)]


def _paths(nodes, shifts, supported):
    # Sparse minimum-cost path cover on the full time-ordered graph.
    # An observation may have at most one predecessor and one successor.
    n = len(nodes)
    if not n:
        return
    times = np.array([node[0][0]//2 for node in nodes])
    native = np.array([np.mean([p[0] for t,p in node],axis=0) for node in nodes])
    # In a mixed pair only the independently registered observation can
    # serve as an anchor. Never assign its shift to the unsupported repeat.
    unique,counts=np.unique(supported,return_counts=True)
    valid=set(unique[counts>=3])
    pos=native.copy()
    labels=np.full(n,-1)
    for k,node in enumerate(nodes):
        ids={supported[t] for t,_ in node if supported[t] in valid}
        if len(ids)==1:
            labels[k]=ids.pop()
            pos[k]=np.mean([p[0]-shifts[t] for t,p in node if supported[t]==labels[k]],axis=0)
    tree,rawtree = cKDTree(pos),cKDTree(native)
    rows, cols, costs = list(range(n)), list(range(n,2*n)), [1.]*n
    for i,j in sorted(tree.query_pairs(7.5) | rawtree.query_pairs(7.5)):
        dt = times[j]-times[i]
        if dt < 1:
            continue
        registered = labels[i]>=0 and labels[i]==labels[j]
        loc,search = (pos,tree) if registered else (native,rawtree)
        # With no drift evidence a large coherent jump could be replacement.
        # Faraway reappearances must start a fresh column.
        if dt>8 and not registered:
            continue
        radius = 4.25 if not registered else 4.
        if dt>1:
            # Broaden the search only across a real gap, never to skip
            # an intervening track and splice its endpoints together.
            radius += min(5.,1.05*(dt-1))
        gap_cost = min(.57, .15*np.log2(dt))
        dist = np.linalg.norm(loc[i]-loc[j])
        c = .005 + gap_cost + (dist/radius)**2
        if c < 1 and dt>1:
            center = (loc[i]+loc[j])/2
            if any(times[i]<times[h]<times[j] for h in search.query_ball_point(center,6)):
                continue
        if c < 1:
            rows.append(i)
            cols.append(j)
            costs.append(c)
    matrix = coo_matrix((costs,(rows,cols)),shape=(n,2*n)).tocsr()
    r,s = min_weight_full_bipartite_matching(matrix)
    successor = {i:j for i,j in zip(r,s) if j<n}
    starts = sorted(set(range(n))-set(successor.values()))
    for i in starts:
        path = [nodes[i]]
        while i in successor:
            i = successor[i]
            path.append(nodes[i])
        yield path


def analyze(trace, network=None):
    """Native observations plus registration evidence. A disconnected shift is unknown."""
    data=np.asarray(trace,dtype=np.float32)
    n=len(data)
    if data.shape!=(n,256,256) or n%2 or not np.isfinite(data).all():
        raise ValueError("Expected finite pairs of 256 by 256 maps")
    proposals,backgrounds=[],[]
    for im in data:
        peaks,bg=_detect(im)
        proposals.append(peaks)
        backgrounds.append(bg)
    if network is None:
        network=register(backgrounds)
    shifts,comp,se,edges=network
    drift=[]
    for t in range(n-1):
        ok=bool(comp[t]==comp[t+1])
        drift.append((shifts[t+1]-shifts[t] if ok else np.full(2,np.nan),
                      se[t,t+1] if ok else np.inf,ok))
    _separate_texture(data,proposals,shifts,comp)
    nodes = [node for t in range(0,n,2)
             for node in _pair(t,proposals[t],proposals[t+1],shifts,comp)]
    tracks = []
    for path in _paths(nodes,shifts,comp):
        readings = [item for node in path for item in node]
        evidence = [p[1] for t,p in readings]
        # Suppress chance coincidences. Strong observations in different
        # settings can support a path even if one repeat has dropped out.
        if len(path)<min(2,n//2) or len(readings)<min(3,n):
            continue
        if max(evidence)<5.7 and (len(path)<3 or np.mean(evidence)<4.6):
            continue
        if n==2 and min(evidence)<5:
            continue
        tracks.append(readings)
    yx = np.full((n,len(tracks),2), np.nan)
    z = np.zeros(yx.shape[:2])
    for k,track in enumerate(tracks):
        for t,(pos,score,sign,width) in track:
            yx[t,k], z[t,k] = pos, score*sign
    return yx, z!=0, dict(z=z, drift=drift, shifts=shifts, component=comp, se=se, edges=edges)


def predict(trace):
    """Return (native axis-0/axis-1 locations, observed mask), by scan and site."""
    return analyze(trace)[:2]
