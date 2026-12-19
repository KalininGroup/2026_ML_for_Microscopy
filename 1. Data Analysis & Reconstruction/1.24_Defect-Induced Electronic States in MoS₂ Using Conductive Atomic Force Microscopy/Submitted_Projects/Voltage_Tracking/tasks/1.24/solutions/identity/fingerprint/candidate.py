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


def _motion(a, b):
    # Require consistent masked-background evidence over disjoint source tiles.
    maps = []
    for y in (16,96,176):
        for x in (16,96,176):
            src = a[y:y+64,x:x+64]
            if np.mean(src**2) < .18:
                continue
            maps.append(cv2.matchTemplate(b[y-16:y+80,x-16:x+80], src,
                                          cv2.TM_CCORR_NORMED))
    if len(maps) < 5:
        return np.zeros(2), 0., 0., 0, False
    cc = np.mean(maps, axis=0)
    y,x = np.unravel_index(abs(cc).argmax(), cc.shape)
    sign = np.sign(cc[y,x])
    votes = int((np.array(maps)[:,y,x]*sign > .055).sum())
    strength = float(abs(cc[y,x]))
    yy,xx = np.ogrid[:33,:33]
    rest = cc[(yy-y)**2+(xx-x)**2 > 5**2]
    prominence = float((strength-abs(np.median(rest)))/max(np.std(rest),.001))
    ok = strength>.09 and prominence>4.5 and votes>=5 and 0<min(y,x,32-y,32-x)
    peak = _refine(cc,y,x) if ok else np.array([y,x])
    return peak-16, strength, prominence, votes, bool(ok)


def _separate_texture(data, proposals, shifts, unsupported):
    # Only use stretches with independently supported image registration.
    # A time mean in registered coordinates estimates persistent texture.
    # Require signed spatial support in the original map too, since the
    # residual alone would put a negative ghost into an empty scan.
    edges = np.r_[0, np.flatnonzero(np.diff(unsupported))+1, len(data)]
    for start,stop in zip(edges,edges[1:]):
        if stop-start < 6:
            continue
        def translate(a,v):
            mat = np.array([[1.,0.,v[1]],[0.,1.,v[0]]])
            return cv2.warpAffine(a,mat,(256,256))
        total = np.zeros((256,256),np.float32)
        count = np.zeros_like(total)
        offsets = shifts[start:stop] - np.median(shifts[start:stop],axis=0)
        clean = []
        for image,off in zip(data[start:stop],offsets):
            x = image-np.median(image,axis=0)
            x -= np.median(x,axis=1)[:,None]
            x /= max(_scale(_blur(x,1.1)-_blur(x,4)),1e-12)
            clean.append(x)
            total += translate(x,-off)
            count += translate(np.ones_like(x),-off)
        texture = total/np.maximum(count,1)
        for t,(x,off) in enumerate(zip(clean,offsets),start):
            residual = x-translate(texture,off)
            strong, _ = _detect(residual)
            raw = _blur(x,2.7)-_blur(x,8)
            raw /= max(_scale(raw),1e-12)
            support = translate(count,off)
            for p,z,s,w in strong:
                y,h = np.rint(p).astype(int)
                if z<6 or raw[y,h]*s<2 or support[y,h] < 5:
                    continue
                near = [a for a in proposals[t] if np.linalg.norm(a[0]-p)<5]
                if not near or all(a[2]==s and a[1]<z for a in near):
                    proposals[t] = [a for a in proposals[t] if np.linalg.norm(a[0]-p)>=5]
                    proposals[t].append((p,z,s,w))


def _pair(t, a, b, shifts):
    # Optional one-to-one pairing with dummy columns for absent counterparts.
    cost = np.full((len(a),len(b)+len(a)), 1.)
    for i,(p,z,s,w) in enumerate(a):
        for j,(q,u,r,v) in enumerate(b):
            if s != r:
                continue
            dist = np.linalg.norm(q-p-shifts[t+1]+shifts[t])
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
    pos = np.array([np.mean([p[0]-shifts[t] for t,p in node],axis=0)
                    for node in nodes])
    tree = cKDTree(pos)
    rows, cols, costs = list(range(n)), list(range(n,2*n)), [1.]*n
    for i,j in tree.query_pairs(7.5, output_type='ndarray'):
        dt = times[j]-times[i]
        if dt < 1:
            continue
        end, start = nodes[i][-1][0], nodes[j][0][0]
        registered = supported[end] == supported[start]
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
        dist = np.linalg.norm(pos[i]-pos[j])
        c = .005 + gap_cost + (dist/radius)**2
        if c < 1 and dt>1:
            center = (pos[i]+pos[j])/2
            if any(times[i]<times[h]<times[j] for h in tree.query_ball_point(center,6)):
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


# Association is evaluated between detected, paired nodes in each spatial path.
# Unknown count, gains, and native polarities. Gaps never create observations.
from pathlib import Path
from scipy.special import expit
from functools import lru_cache

@lru_cache(maxsize=1)
def _params():
    with np.load(Path(__file__).with_name('weights.npz'),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def _linear(x, key):
    w = _params()
    return x @ w[key+'.weight'].T + w[key+'.bias']


def _silu(x):
    return x * expit(x)


def _tower(x):
    x = _silu(_linear(x,'tower.0'))
    return _linear(_silu(_linear(x,'tower.2')),'tower.4')


def _logits(a, b):
    x, y = np.split(_tower(np.concatenate([a,b])), 2)
    return _compare(x,y)


def _compare(x,y):
    h = np.concatenate([abs(x-y), .5*(x+y)], axis=1)
    return _linear(_silu(_linear(h,'head.0')),'head.2').ravel()


_GRID = np.arange(-10,11,2,dtype=np.float32)
_RING = (_GRID[:,None]**2 + _GRID[None,:]**2 >= 81)


def _patches(data, nodes):
    # Compute only at measured peaks. Median stripe correction before smoothing.
    by_frame = {}
    for node in nodes:
        for t, (p,z,s,w) in node:
            by_frame.setdefault(t,[]).append((p,s))
    result = {}
    for t, entries in by_frame.items():
        im = data[t]
        f = im - np.median(im,axis=0)
        f -= np.median(f,axis=1)[:,None]
        f = _blur(f,1.3)
        for p,sign in entries:
            y,x = p
            crop = cv2.getRectSubPix(f,(21,21),(float(x),float(y)))[::2,::2]
            crop = (crop-crop[_RING].mean())*sign
            scale = max(abs(crop[4:7,4:7].mean()),1e-20)
            result[t,id(p)] = np.clip(crop/scale,-1.5,2.).ravel()
    return result


def _edges(path, patches, shifts, unsupported, method):
    """Score proposed links. Smaller margins indicate less support."""
    p = np.array([np.mean([o[0]-shifts[t] for t,o in node],axis=0) for node in path])
    times = np.array([node[0][0]//2 for node in path])
    gap = np.diff(times)
    unreg = np.array([unsupported[x[-1][0]]!=unsupported[y[0][0]] for x,y in zip(path,path[1:])])
    dist = np.linalg.norm(np.diff(p,axis=0),axis=1)
    geometry = unreg & (dist > 4.1 + .7*(gap-1))
    if method=='spatial':
        return times, geometry, np.full(len(gap), np.inf)
    a = np.array([np.mean([patches[t,id(o[0])] for t,o in node],axis=0) for node in path])
    left = np.stack([a[max(0,i-3):i].mean(0) for i in range(1,len(a))])
    right = np.stack([a[i:i+3].mean(0) for i in range(1,len(a))])
    x = np.concatenate([a[:-1],left])
    y = np.concatenate([a[1:],right])

    def context(values, default):
        out=[]
        for i in range(len(values)):
            baseline=np.r_[values[max(i-2,0):i], values[i+1:i+3]]
            out.append(np.mean(baseline) if len(baseline) else default)
        return np.asarray(out)

    def jump(z, floor):
        now,avg = np.split(np.linalg.norm(z[:len(x)]-z[len(x):],axis=1),2)
        return (.58*now+.42*avg)/(context(now,2*floor)+floor)

    if method=='cosine':
        unit=np.concatenate([x,y])
        unit=unit/np.maximum(np.linalg.norm(unit,axis=1,keepdims=True),1e-10)
        ci,cw=np.split((unit[:len(x)]*unit[len(x):]).sum(1),2)
        evidence=20*(.5*ci+.5*cw-context(ci,.97)) + 4*(1.55-jump(unit,.06)) - 1.5
    elif method=='learned':
        z=_tower(np.concatenate([x,y]))
        immediate,window=np.split(_compare(*np.split(z,2)),2)
        # Compare the learned same-site log odds and embedding jump to the
        # normal variation on either side. The final margin is not a probability.
        evidence=(.32*immediate+.23*window-.5*context(immediate,3.)+1.6
                  + 3*(1.55-jump(z,.34)) + 2.)
    else:
        raise ValueError(method)
    # Less context at endpoints. Be cautious after gaps and displacements.
    evidence[[0,-1]] += 2.4
    evidence += 1.4*~unreg - .6*(gap>1) - .55*np.maximum(dist-1.6,0)
    # Persistent registered texture reverses in polarity-normalized patches.
    # In that case the contrast reversal alone cannot support a change.
    sign = np.array([node[0][1][2] for node in path])
    evidence[~unreg & (sign[:-1]!=sign[1:])] = np.inf
    return times, geometry, evidence


def _decisions(scores, bonus=3.0):
    # A simultaneous appearance discontinuity at several sites increases
    # uncertainty for borderline links only. The adjusted margin must be a local minimum.
    votes={}
    for times,_,margin in scores:
        for i,m in enumerate(margin):
            votes.setdefault((times[i],times[i+1]),[]).append(m < 0)
    shared={k for k,v in votes.items() if sum(v)>=2 and 2*sum(v)>=len(v)}
    for times,geometry,margin in scores:
        adjusted=margin.copy()
        for i in range(len(margin)):
            if (times[i],times[i+1]) in shared:
                adjusted[i]-=bonus
        padded=np.pad(adjusted,1,constant_values=np.inf)
        local=(adjusted<=padded[:-2]) & (adjusted<padded[2:])
        yield geometry | (local & (adjusted<0))


def _associate(paths, data, shifts, unsupported, method='learned'):
    if len(data)==2:
        yield from paths
        return
    paths = [path for path in paths if len(path)>=2]
    patches = {} if method=='spatial' else _patches(data,[node for path in paths for node in path])
    scores = [_edges(path,patches,shifts,unsupported,method) for path in paths]
    bonus = 1.5 if method=='cosine' else 3.0
    for path,mask in zip(paths,_decisions(scores,bonus)):
        cuts = np.flatnonzero(mask)+1
        for lo,hi in zip(np.r_[0,cuts],np.r_[cuts,len(path)]):
            yield path[lo:hi]



def analyze(trace, method="learned"):
    """Return coordinates, validity and evidence. No unobserved positions are filled."""
    data = np.asarray(trace, dtype=np.float32)
    n = len(data)
    if data.shape != (n,256,256) or n%2:
        raise ValueError("Expected pairs of 256 by 256 maps")
    proposals, drift = [], []
    last = None
    shifts = np.zeros((n,2))
    unsupported = np.zeros(n,int)
    for t,im in enumerate(data):
        if not np.isfinite(im).all():
            raise ValueError("Current maps must be finite")
        peaks, bg = _detect(im)
        proposals.append(peaks)
        if last is not None:
            move = _motion(last,bg)
            drift.append(move)
            shifts[t] = shifts[t-1] + (move[0] if move[-1] else 0)
            unsupported[t] = unsupported[t-1] + int(not move[-1])
        last = bg
    _separate_texture(data, proposals, shifts, unsupported)
    nodes = [node for t in range(0,n,2)
             for node in _pair(t,proposals[t],proposals[t+1],shifts)]
    tracks = []
    paths = _paths(nodes,shifts,unsupported)
    for path in _associate(paths,data,shifts,unsupported,method):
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
    return yx, z!=0, dict(z=z, drift=drift, shifts=shifts)


def predict(trace):
    """Return (native axis-0/axis-1 locations, observed mask), by scan and site."""
    return analyze(trace)[:2]
