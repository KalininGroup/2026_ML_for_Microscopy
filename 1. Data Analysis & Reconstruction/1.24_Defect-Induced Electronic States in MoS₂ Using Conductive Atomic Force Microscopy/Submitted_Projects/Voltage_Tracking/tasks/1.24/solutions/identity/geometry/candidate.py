"""Relative geometry and recurring features in paired current maps.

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


def _detect(image, threshold=3.05):
    x = image - np.median(image, axis=0)
    x -= np.median(x, axis=1)[:,None]
    fine, core, large = (_blur(x, s) for s in (1.1, 2.7, 8))
    d = core-large
    scale = max(_scale(d), float(np.max(abs(d)))*1e-5, 1e-15)
    z = abs(d)/scale
    peaks = np.argwhere((z == cv2.dilate(z, np.ones((13,13), np.uint8))) & (z >= threshold))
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
                if z<5.4 or raw[y,h]*s<1.6 or support[y,h] < 5:
                    continue
                near = [a for a in proposals[t] if np.linalg.norm(a[0]-p)<5]
                if not near or all(a[2]==s and a[1]<z for a in near):
                    proposals[t] = [a for a in proposals[t] if np.linalg.norm(a[0]-p)>=5]
                    proposals[t].append((p,z,s,w))



def _match(log_odds, threshold=.72):
    """One-to-one MAP with a private null column per row.

    Local confidence normalizes over the null, competitors for the peak
    and competitors for the track. These are model weights, not calibrated.
    """
    m,n=log_odds.shape
    if not m or not n:
        return
    a=np.exp(np.clip(log_odds,-80,40))
    cost=np.column_stack((-log_odds,np.zeros((m,m))))
    rs,cs=a.sum(1),a.sum(0)
    for i,j in zip(*linear_sum_assignment(cost)):
        if j>=n:
            continue
        p=a[i,j]/(1+rs[i]+cs[j]-a[i,j])
        if p>=threshold:
            yield int(i),int(j),float(p)


def _pair(t,a,b,shifts):
    odds=np.full((len(a),len(b)),-100.)
    for i,(p,z,s,w) in enumerate(a):
        for j,(q,u,r,v) in enumerate(b):
            if s==r:
                d=q-p-shifts[t+1]+shifts[t]
                odds[i,j]=4.55-.5*d.dot(d)/1.9**2-.5*abs(w-v)
    left,right=set(),set()
    for i,j,prob in _match(odds):
        if max(a[i][1],b[j][1])>=4.15:
            left.add(i)
            right.add(j)
            yield [(t,a[i]), (t+1,b[j])]
    for k,items,taken in [(t,a,left),(t+1,b,right)]:
        for i,item in enumerate(items):
            if i not in taken and item[1]>=5.1:
                yield [(k,item)]


def _graph(nodes,shifts,unsupported):
    """Symmetric global path cover. A gap may bridge, a jump may not."""
    if not nodes:
        return
    n=len(nodes)
    pos=np.array([np.mean([p[0]-shifts[t] for t,p in node],0) for node in nodes])
    times=np.array([node[0][0]//2 for node in nodes])
    tree=cKDTree(pos)
    rows,cols,costs=list(range(n)),list(range(n,2*n)),[1.]*n
    for i,j in tree.query_pairs(12,output_type='ndarray'):
        dt=times[j]-times[i]
        if dt<1:
            continue
        registered=unsupported[nodes[i][-1][0]]==unsupported[nodes[j][0][0]]
        if dt>12 and not registered and np.linalg.norm(pos[j]-pos[i])>5.5:
            continue
        d=np.linalg.norm(pos[j]-pos[i])
        # Diffusive uncertainty across missing settings, capped even for long gaps.
        radius=4.05 if registered else min(10.,4.25+1.25*(dt-1))
        cost=.005+min(.48,.11*np.log2(dt))+(d/radius)**2
        if cost>=1:
            continue
        if dt>1:
            intermediate=tree.query_ball_point((pos[i]+pos[j])/2,5.6)
            if any(times[i]<times[h]<times[j] for h in intermediate):
                continue
        rows.append(i)
        cols.append(j)
        costs.append(cost)
    matrix=coo_matrix((costs,(rows,cols)),shape=(n,2*n)).tocsr()
    r,s=min_weight_full_bipartite_matching(matrix)
    successor={i:j for i,j in zip(r,s) if j<n}
    for i in sorted(set(range(n))-set(successor.values())):
        path=[nodes[i]]
        while i in successor:
            i=successor[i]
            path.append(nodes[i])
        # Do not let a lone unmatched scan bridge a remote fragment.
        def isolated(a,b):
            return len(a)==1 and abs(a[0][0]//2-b[0][0]//2)>2
        if len(path)>1 and isolated(path[0],path[1]):
            path=path[1:]
        if len(path)>1 and isolated(path[-1],path[-2]):
            path=path[:-1]
        readings=[item for node in path for item in node]
        scores=[p[1] for _,p in readings]
        if len(path)<min(2,len(shifts)//2) or len(readings)<min(3,len(shifts)):
            continue
        if max(scores)<5.7 and (len(path)<3 or np.mean(scores)<4.6):
            continue
        if len(shifts)==2 and min(scores)<5:
            continue
        yield readings


def _center(v):
    """Bound the influence of distant votes about a free 2-D displacement."""
    c=np.median(v,axis=0)
    r=np.linalg.norm(v-c,axis=-1)
    scale=max(.75,np.median(r))
    w=1/(1+(r/(2*scale))**2)
    return np.average(v,axis=0,weights=w),scale


def _relative(points):
    # Train free offsets and scatter only on simultaneous detections.
    visible=np.isfinite(points[:,:,0])
    graph=[{} for _ in visible.T]
    for i,j in zip(*np.triu_indices(visible.shape[1],1)):
        mask=visible[:,i]&visible[:,j]
        if mask.sum()<4 or np.count_nonzero(mask[::2]|mask[1::2])<3:
            continue
        delta,scatter=_center(points[mask,i]-points[mask,j])
        if scatter<4:
            graph[i][j]=(delta,scatter)
            graph[j][i]=(-delta,scatter)
    return graph


def _stitch(tracks,shifts):
    """Reconnect broken paths using common neighbors, with an explicit null."""
    if len(tracks)<3:
        return tracks
    points=np.full((len(shifts),len(tracks),2),np.nan)
    for k,path in enumerate(tracks):
        for t,(p,*_) in path:
            points[t,k]=p-shifts[t]
    graph=_relative(points)
    bounds=[(x[0][0]//2,x[-1][0]//2) for x in tracks]
    odds=np.full((len(tracks),len(tracks)),-100.)
    for i,g in enumerate(graph):
        for j,h in enumerate(graph):
            gap=bounds[j][0]-bounds[i][1]
            shared=g.keys() & h.keys()
            if gap<2 or not shared:
                continue
            delta=np.array([g[k][0]-h[k][0] for k in shared])
            error=np.median(np.linalg.norm(delta,axis=1))
            odds[i,j]=4.6-.5*(error/1.35)**2-.22*np.log2(gap)
    next_id={i:j for i,j,p in _match(odds,.82)}
    # An isolated excursion during a break is ambiguous if it never
    # coexists with the recurring site and falls within one spot width.
    uncertain=set()
    for i,j in next_id.items():
        for k,(a,b) in enumerate(bounds):
            if bounds[i][1]<a<=b<bounds[j][0] and k not in next_id and k not in next_id.values():
                common=graph[i].keys() & graph[j].keys() & graph[k].keys()
                dist=[np.linalg.norm(graph[k][m][0]-(graph[i][m][0]+graph[j][m][0])/2)
                      for m in common]
                if dist and np.median(dist)<9:
                    uncertain.add(k)
    paths=[]
    for i in sorted(set(range(len(tracks)))-set(next_id.values())-uncertain):
        path=list(tracks[i])
        while i in next_id:
            i=next_id[i]
            path+=tracks[i]
        paths.append(path)
    return paths



def _forecasts(points):
    """Two-sided predictions in registered space, never reported as detections."""
    n,k=points.shape[:2]
    graph=_relative(points)
    prior=np.full_like(points,np.nan)
    peers=np.full_like(points,np.nan)
    spread=np.zeros((n,k))
    vis=np.isfinite(points[:,:,0])
    for i,neighbors in enumerate(graph):
        seen=np.flatnonzero(vis[:,i])
        for t in range(n):
            # Leave both members of this repeat pair out of the temporal estimate.
            l=seen[seen<t-t%2]
            r=seen[seen>=t-t%2+2]
            left=l[-1] if len(l) else None
            right=r[0] if len(r) else None
            if left is None and right is None:
                continue
            if not vis[t,i] and (left is None or right is None):
                if not vis[t^1,i]:
                    continue
            if left is None or right is None:
                pred=points[right if left is None else left,i]
            else:
                pred=points[left,i]+(points[right,i]-points[left,i])*((t-left)/(right-left))
            votes=[points[t,j]+d for j,(d,s) in neighbors.items() if vis[t,j]]
            sigma=1.6+.17*min(8,min(abs(seen[seen//2!=t//2]-t)))
            if votes:
                center,disagreement=_center(np.array(votes))
                if disagreement<3.5:
                    peers[t,i]=center
                    # Inter-site displacements can evolve slowly. Shrink toward
                    # temporal support when the learned offset is imprecise.
                    scale=np.median([s for j,(d,s) in neighbors.items() if vis[t,j]])
                    weight=min(.83,sigma**2/(sigma**2+scale**2+disagreement**2))
                    pred=weight*center+(1-weight)*pred
                    sigma=max(1.35,sigma*(1-.35*weight))
            prior[t,i]=pred
            spread[t,i]=sigma
    return prior,peers,spread


def _broad(image,peaks,centers):
    # Secondary scale only inside a geometry-supported search. A prediction
    # supplies a search region, never the measured position.
    missing=[p for p in centers if np.isfinite(p[0]) and
             not any(np.linalg.norm(q-p)<4 for q,*_ in peaks)]
    if not missing:
        return
    x=image-np.median(image,axis=0)
    x-=np.median(x,axis=1)[:,None]
    core=_blur(x,4.)
    d=core-_blur(x,11.)
    z=abs(d)/max(_scale(d),1e-15)
    mx=cv2.dilate(z,np.ones((9,9),np.uint8))
    for p in missing:
        y,h=np.rint(p).astype(int)
        if min(y,h,255-y,255-h)<16:
            continue
        dy,dx=np.unravel_index(z[y-4:y+5,h-4:h+5].argmax(),(9,9))
        y,h=y+dy-4,h+dx-4
        if z[y,h]<3.65 or z[y,h]!=mx[y,h]:
            continue
        q=_refine(d,y,h)
        if np.linalg.norm(q-p)>3.6 or any(np.linalg.norm(v-q)<6 for v,*_ in peaks):
            continue
        r=np.array([0,8,11,8,0,-8,-11,-8])
        radial=(core[y,h]-core[y+r,h+np.roll(r,2)])/d[y,h]
        if np.percentile(radial,20)>.48:
            peaks.append((q,float(z[y,h]),np.sign(d[y,h]),1.))


def analyze(trace):
    data=np.asarray(trace,dtype=np.float32)
    n=len(data)
    if data.shape!=(n,256,256) or n%2 or not np.isfinite(data).all():
        raise ValueError("Expected finite paired native 256 by 256 maps")
    proposals,drift=[],[]
    shifts=np.zeros((n,2))
    unsupported=np.zeros(n,int)
    last=None
    for t,image in enumerate(data):
        peaks,bg=_detect(image)
        proposals.append(peaks)
        if last is not None:
            move=_motion(last,bg)
            drift.append(move)
            shifts[t]=shifts[t-1]+(move[0] if move[-1] else 0)
            unsupported[t]=unsupported[t-1]+int(not move[-1])
        last=bg
    _separate_texture(data,proposals,shifts,unsupported)
    nodes=[node for t in range(0,n,2)
           for node in _pair(t,proposals[t],proposals[t+1],shifts)]
    tracks=_stitch(list(_graph(nodes,shifts,unsupported)),shifts)
    shape=(n,len(tracks))
    init=np.full(shape+(2,),np.nan)
    signs=np.zeros(shape)
    claimed={}
    for i,track in enumerate(tracks):
        for t,(pos,z,s,w) in track:
            init[t,i]=pos-shifts[t]
            signs[t,i]=s
            claimed[t,id(pos)]=i
    prior,peers,spread=_forecasts(init)
    observed=np.full_like(init,np.nan)
    prob=np.zeros(shape)
    strength=np.zeros(shape)
    for t,peaks in enumerate(proposals):
        eligible=(signs[t]==0)&((signs[t^1]!=0)|np.isfinite(peers[t,:,0]))
        _broad(data[t],peaks,prior[t,eligible]+shifts[t])
        log_odds=np.full((len(tracks),len(peaks)),-100.)
        for i in range(len(tracks)):
            seed=np.isfinite(init[t,i,0])
            center=prior[t,i]
            if not seed and not np.isfinite(center[0]):
                continue
            for j,(p,z,s,w) in enumerate(peaks):
                if claimed.get((t,id(p)),i)!=i:
                    continue
                if signs[t^1,i] and s!=signs[t^1,i]:
                    continue
                d=0.
                if np.isfinite(center[0]):
                    d=np.linalg.norm(p-shifts[t]-center)/spread[t,i]
                if not seed:
                    if not signs[t^1,i] and np.any(np.linalg.norm(init[t]-p+shifts[t],axis=1)<10):
                        continue
                    # No uncontrolled extrapolation over a change point.
                    if d>2.45 or z<3.2 or not signs[t^1,i] and z<3.9:
                        continue
                    if not signs[t^1,i] and (not np.isfinite(peers[t,i,0]) or np.linalg.norm(p-shifts[t]-peers[t,i])>3.9):
                        continue
                bonus=1.5 if (t,id(p)) in claimed else 0.
                log_odds[i,j]=1.7+min(2.4,.65*(z-3.35))+bonus-.5*d*d
        for i,j,q in _match(log_odds,.68):
            p,z,s,w=peaks[j]
            observed[t,i],strength[t,i],prob[t,i]=p,s*z,q
    conflict=strength[::2]*strength[1::2]<0
    mask=np.repeat(conflict,2,axis=0)
    observed[mask]=np.nan
    strength[mask]=prob[mask]=0.
    valid=strength!=0
    # A local hypothesis may dissolve after its neighbors reject a jump.
    keep=valid.sum(0)>=min(3,n)
    pred=prior+shifts[:,None,:]
    pred[valid]=np.nan
    return observed[:,keep],valid[:,keep],dict(z=strength[:,keep],
        probability=prob[:,keep],predicted=pred[:,keep],shifts=shifts,drift=drift)


def predict(trace):
    """Return only directly observed native coordinates, with NaN elsewhere."""
    return analyze(trace)[:2]


def _across(a,b):
    # Reverse setting order only. Repeats remain in acquisition order.
    other=b.reshape(len(b)//2,2,b.shape[1],2)[::-1].reshape(b.shape)
    pairs=[]
    for i,j in np.ndindex(a.shape[1],b.shape[1]):
        d=other[:,j]-a[:,i]
        seen=np.isfinite(d[:,0])
        if seen.sum()<min(3,len(a)) or (seen[::2]|seen[1::2]).sum()<min(2,len(a)//2):
            continue
        center,scale=_center(d[seen])
        if np.linalg.norm(center)<24 and scale<6:
            pairs.append((i,j,center,scale,int(seen.sum())))
    odds=np.full((a.shape[1],b.shape[1]),-100.)
    for i,j,d,scale,count in pairs:
        # Distinct site votes for common drift. Repeated matches to the
        # same endpoint cannot supply independent evidence.
        supporting=[e for u,v,e,_,_ in pairs if i!=u and j!=v and np.linalg.norm(d-e)<5]
        if supporting:
            offset,_=_center(np.array(supporting))
            loss=.5*(np.linalg.norm(d-offset)/2.8)**2+.5*(np.linalg.norm(d)/15)**2
        else:
            loss=.5*(np.linalg.norm(d)/3.3)**2
        odds[i,j]=3.4+min(2.,np.log(count/2))-.25*scale-loss
    return list(_match(odds,.8))


def join(a,b):
    if len(a)!=len(b) or len(a)%2:
        raise ValueError("Need equal paired sweeps")
    links=_across(a,b)
    ids={j:i for i,j,p in links}
    for j in range(b.shape[1]):
        if j not in ids:
            ids[j]=a.shape[1]+len(ids)-len(links)
    coords=np.full((2*len(a),a.shape[1]+b.shape[1]-len(links),2),np.nan)
    coords[:len(a),:a.shape[1]]=a
    for j,k in ids.items():
        coords[len(a):,k]=b[:,j]
    return coords,np.isfinite(coords[:,:,0]),links,ids


def predict_sweeps(down,up):
    """Opposite voltage sweeps, concatenated in native acquisition order."""
    if len(down)!=len(up):
        raise ValueError("Need equal paired sweeps")
    return join(predict(down)[0],predict(up)[0])[:2]

