"""Dataset 3 only. Feature extraction and inference use anonymous masks."""
import json, itertools, argparse
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.ndimage import label, find_objects
from pathlib import Path

def evidence(image, mask):
    """Inspect the lamella and protective film. Never remove defect pixels."""
    tissue = mask == 2
    film = mask == 1
    labels, n = ndi.label(tissue, np.ones((3, 3), dtype=bool))
    areas = np.bincount(labels.ravel(), minlength=2)[1:]
    width = tissue.any(0).sum()
    coverage = (tissue.any(0) & film.any(0)).sum() / max(1, width)
    continuity = areas.max() / max(1, tissue.sum())
    # Compare brightness just across the outer specimen boundary at two scales.
    specimen = tissue | film | (mask == 3)
    y, x = np.nonzero(ndi.binary_dilation(specimen) & ~specimen)
    radius = max(1, round(min(mask.shape) / 256))
    contrast = 0.
    if len(y):
        smooth = ndi.gaussian_filter(specimen.astype(float), radius)
        dy, dx = (d[y, x] for d in np.gradient(smooth))
        norm = np.maximum(np.hypot(dx, dy), 1e-9)
        for distance in (radius + 1, 3 * radius + 1):
            yy = np.rint(distance * dy / norm).astype(int)
            xx = np.rint(distance * dx / norm).astype(int)
            ok = ((y >= abs(yy)) & (y + abs(yy) < mask.shape[0]) &
                  (x >= abs(xx)) & (x + abs(xx) < mask.shape[1]))
            a, b = (y+yy)[ok], (x+xx)[ok]
            c, d = (y-yy)[ok], (x-xx)[ok]
            valid = specimen[a, b] & ~specimen[c, d]
            if valid.any():
                contrast += .5 * np.median(abs(image[a,b] - image[c,d])[valid])
    return dict(coverage=float(coverage), continuity=float(continuity),
                contrast=float(contrast), components=int(n),
                lamella_px=int(tissue.sum()), defect_px=int((mask == 3).sum()))

def alignment(grey, mask):
    """Mean adjacent jump across lamella edges with stable labels 3 px farther out."""
    samples = []
    for g, m in ((grey, mask), (grey.T, mask.T)):
        left, right = m[:, 3:-4], m[:, 4:-3]
        edge = (left == 2) != (right == 2)
        stable = (m[:, :-7] == left) & (m[:, 7:] == right)
        y, x = np.nonzero(edge & stable)
        samples.append(np.abs(g[y, x+3] - g[y, x+4]))
    jumps = np.concatenate(samples)
    return float(jumps.mean()) if jumps.size else None

def structural(masks):
    """Return the sum of two class-specific leave-one-out flags per candidate."""
    flags = np.zeros((4, 2), dtype=int)
    for h, (label, limit, margin) in enumerate([(2, .95, .05), (1, .85, .10)]):
        binary = masks == label
        areas = binary.sum((1, 2))
        if np.count_nonzero(areas) < 3:
            continue
        pairs = {(a,b): 2*np.count_nonzero(binary[a] & binary[b])/(areas[a]+areas[b])
                 for a,b in itertools.combinations(range(4), 2)}
        for j in range(4):
            others = np.mean([v for p,v in pairs.items() if j not in p])
            own = np.mean([v for p,v in pairs.items() if j in p])
            flags[j,h] = others >= limit and others-own >= margin
    return flags


def local(g, m, dx, dy):
    if dx <= 0 or dy <= 0 or not np.isfinite([dx,dy]).all():
        raise ValueError("Need positive pixel sizes in micrometers")
    tissue = (m == 2) | (m == 3)
    bottom = len(m)-1-tissue[::-1].argmax(0)
    x = np.flatnonzero(tissue.any(0) & (bottom < len(m)-1))
    y = bottom[x]
    # Count only contiguous film immediately below each lower surface pixel.
    t = np.zeros(len(x), int)
    live = np.arange(len(x))
    while len(live):
        v = y[live]+1+t[live]
        live = live[v < len(m)]
        live = live[m[y[live]+1+t[live],x[live]] == 1]
        t[live] += 1
    film = t*dy
    vacuum = m[y+1,x] == 4
    edge_crack = m[y,x] == 3
    # Restrict to locally supported film span. Do not penalize internal holes.
    anchors = np.flatnonzero(film > 0)
    inside = np.zeros(len(x), bool)
    if len(anchors):
        inside = (x >= x[anchors[0]]) & (x <= x[anchors[-1]])
    edge = inside & edge_crack
    thin = film < .25
    supported = edge & (vacuum | ((film > 0) & thin))
    area = np.count_nonzero(m == 3)*dx*dy
    # Signed local edge evidence: absolute jump at defect vs adjacent parallel jumps.
    evidence = []
    for a,b in [(g,m),(g.T,m.T)]:
        p,q = b[:,1:-2], b[:,2:-1]
        yy,xx = np.where(((p == 2)&(q == 3)) | ((p == 3)&(q == 2)))
        xx += 1
        if len(xx):
            evidence.extend(abs(a[yy,xx]-a[yy,xx+1]) -
                            .5*(abs(a[yy,xx-1]-a[yy,xx])+abs(a[yy,xx+1]-a[yy,xx+2])))
    return dict(edge_cols=int(edge.sum()),supported_cols=int(supported.sum()),
                exposed_cols=int((inside & vacuum & ~edge_crack).sum()),
                low_cols=int((inside & thin).sum()),span_cols=int(inside.sum()),
                defect_um2=area, samples=len(evidence),
                local=float(np.mean(evidence)) if evidence else 0.,
                gis=float(supported.sum()/max(1,edge.sum())))

def morphology(m):
    result=[]
    for k in [1,2,3,4]:
        b=m==k
        area=b.sum()
        jumps=turns=singles=0
        for a in [b,b.T]:
            diff=a[:,1:]!=a[:,:-1]
            jumps+=diff.sum()
            turns+=np.count_nonzero(diff[:-1]^diff[1:])
            singles+=np.count_nonzero(diff[:,:-1]&diff[:,1:])
        result.extend([area,jumps,turns/max(1,jumps),singles])
    return result

def shape(m):
    y,x=np.where(m==2)
    gis=(m==1).sum(0)
    t=gis[gis>0]
    f,n=label(m==3,np.ones((3,3)))
    boxes=find_objects(f)
    span=max([max(a.stop-a.start,b.stop-b.start) for a,b in boxes]+[0])
    return [abs(x.mean()/m.shape[1]-.5) if x.size else 1,abs(y.mean()/m.shape[0]-.5) if x.size else 1,
            *([*np.percentile(t,[10,50,90]),len(t)/(np.ptp(np.flatnonzero(gis))+1)] if t.size else [0]*4),
            n,span,np.bincount(f.ravel())[1:].max(initial=0)/max(1,(m==3).sum()),(m==3).sum()/max(1,span)]

def features(a,k):
 b=a==k
 cols=b.sum(0);nz=np.flatnonzero(cols)
 if not len(nz):return [0]*30
 top=b.argmax(0)[nz];bottom=1023-b[::-1].argmax(0)[nz];th=cols[nz]
 spread=nz[-1]-nz[0]+1
 bounds=np.linspace(0,len(nz),9).astype(int)
 def bins(t):return [float(t[l:max(l+1,r)].mean()) for l,r in zip(bounds,bounds[1:])]
 return [spread,len(nz)/spread,(bottom-top+1-th).mean(),np.std(th),np.mean(abs(np.diff(top))) if len(top)>1 else 0,np.mean(abs(np.diff(bottom))) if len(top)>1 else 0]+bins(th)+bins(top)+bins(bottom)

def micro(raw,masks):
 h,w=raw.shape
 d=(masks[0]!=masks[1])|(masks[0]!=masks[2])|(masks[0]!=masks[3])
 r,c=np.where(d)
 a=masks[:,r,c]
 support=(a[:,None]==a[None,:]).sum(1)
 pad=np.pad(raw,3,'edge')
 neigh=np.stack([pad[r+3+j,c+3+k] for j in [-3,0,3] for k in [-3,0,3]])
 scale=max(raw.std(),1e-6)
 vals=[r/h,c/w,neigh.std(0)/scale,abs(neigh[4]-neigh.mean(0))/scale]
 out=[]
 for j in range(4):
  unique=support[j]==1
  binary=np.zeros_like(d);binary[r[unique],c[unique]]=1
  sizes=np.bincount(label(binary,np.ones((3,3)))[0].ravel())[1:]
  stats=[unique.sum(),(support[j]==2).sum(),len(sizes),sum(sizes==1),sum(sizes<=9),sum((sizes>9)&(sizes<=64)),sizes.max(initial=0)]
  stats.extend([(unique&(a[j]==k)).sum() for k in range(5)])
  for v in vals:stats.extend([v[unique].mean(),v[unique].std()] if unique.any() else [0,0])
  out.append(stats)
 return out,d.mean()

def disputed(raw,m):
 raw/=max(1,raw.std())
 y,x=np.where((m[0]!=m[1])|(m[0]!=m[2])|(m[0]!=m[3]))
 ok=(y>=3)&(x>=3)&(y<1021)&(x<1533);y=y[ok];x=x[ok]
 v=m[:,y,x];features=[]
 for dy,dx in [(1,0),(0,1),(-1,0),(0,-1)]:
  w=m[:,y+dy,x+dx];g=abs(raw[y+dy,x+dx]-raw[y,x]);h=abs(raw[y+3*dy,x+3*dx]-raw[y-2*dy,x-2*dx])
  for b in [v!=w,(v!=w)&((v==1)|(w==1)),(v!=w)&((v==3)|(w==3))]:
   n=b.sum(1)
   features.extend([np.log1p(n),(b*g).sum(1)/(1+n),(b*h).sum(1)/(1+n)])
 for c in range(5):features.append(np.log1p(((m==c)[:,1:]!=(m==c)[:,:-1]).sum((1,2))))
 return np.stack(features,1)

def scale(a):
    return (a-a.mean(0))/np.maximum(1e-12,np.ptp(a,axis=0))

def extract(image,masks,dx,dy):
    n=len(masks)
    if n not in (3,4) or masks.shape!=(n,1024,1536) or image.shape!=masks.shape[1:] or masks.dtype.kind not in 'ui' or masks.min()<0 or masks.max()>4:
        raise ValueError('Expected three model masks or four candidates including a proofread mask, 1024 by 1536, classes 0–4')
    masks=masks.astype(np.uint8)
    lo,hi=np.percentile(image,[1,99])
    g=np.clip((image.astype(float)-lo)/max(hi-lo,1.),0,1)
    vac=masks==4
    core=vac.all(0)
    mu=g[core].mean() if core.any() else 0.
    var=g[core].var() if core.any() else 0.
    rows=[]; q=[]; peers=[]; agreement=[]
    for j,m in enumerate(masks):
        contrast=evidence(g,m)['contrast']
        jump=alignment(g,m)
        if jump is None:jump=contrast
        blend=(contrast+jump)/2
        info=local(g,m,dx,dy)
        x=g[vac[j]]
        if not x.size:raise ValueError('Missing vacuum. Inspect manually.')
        fringe=g[vac[j]&~core]
        r=len(fringe)/len(x)
        within=r*(fringe.var()-var) if r else 0.
        between=r*(1-r)*(mu-fringe.mean())**2 if r else 0.
        area=len(x)/g.size
        rows.append([blend,-x.std(),*[info[k] for k in 'defect_um2 edge_cols supported_cols exposed_cols samples local gis'.split()],area,within,between,np.mean(abs(x-mu)),np.percentile(abs(x-mu),90),contrast,jump])
        sh=shape(m);mo=morphology(m)
        q.append([blend,contrast,jump,x.std(),area,*sh[:2],*mo[4:8],*mo[12:],*sh[2:6],*mo[:4],info['exposed_cols'],info['low_cols'],info['span_cols'],*sh[6:],*mo[8:12],*[info[k] for k in 'edge_cols supported_cols defect_um2 samples local gis'.split()]])
        p=[];dice=[]
        for k,b in enumerate(masks):
            if k==j:continue
            cm=np.bincount((m*5+b).ravel(),minlength=25).reshape(5,5)
            a,c,d=cm.sum(1),cm.sum(0),cm.diagonal()
            u=a+c-d
            ds=2*d/np.maximum(1,a+c)
            dice.append(ds[1:].sum()/max(1,(u[1:]>0).sum()))
            p.append([(d/np.maximum(u,1)).sum()/max(1,(u>0).sum()),*ds,*(abs(a-c)/np.maximum(1,np.maximum(a,c))),(a+c-2*d).sum()])
        peers.append(np.mean(dice))
        agreement.append(np.concatenate([np.mean(p,0),np.min(p,0),np.max(p,0)]))
    if n==3:
        q=np.asarray(q)
        return np.column_stack([q,agreement,scale(q)])
    a=np.asarray(rows)
    raw=image.astype('f')
    base=np.column_stack([a[:,:2],peers,structural(masks),a[:,2:],[morphology(m) for m in masks],micro(raw,masks)[0]])
    return np.column_stack([scale(base),scale(np.array([features(m,4) for m in masks])),disputed(raw,masks)])

def read_frame(path,paths):
    with Image.open(path) as im:
        size=json.loads(im.tag_v2[270])['pixel_size']
        raw=np.array(im)
    masks = []
    for candidate in paths:
        with Image.open(candidate) as im:
            masks.append(np.array(im))
    x = extract(raw, np.stack(masks), size['x']*1e6, size['y']*1e6)
    # Peer reductions can differ by roundoff for identical masks.
    for i, j in itertools.combinations(range(len(masks)), 2):
        if np.array_equal(masks[i], masks[j]):
            x[j] = x[i]
    return x

def normalized(x):
    return (x-x.mean(-2,keepdims=True))/(1e-7+x.std(-2,keepdims=True))

def fit(x,identity,q,target):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import ExtraTreesRegressor
    h=identity==0
    z=normalized(x)
    delta=(z[h][:,None,:]-z[~h].reshape(len(z),3,-1)).reshape(-1,z.shape[-1])
    pref=LogisticRegression(C=.03,fit_intercept=False).fit(np.vstack([delta,-delta]),np.repeat([1,0],len(delta)))
    a=x[:,:,:85].reshape(-1,85)
    w=np.linalg.solve(a.T@a+np.eye(85),a.T@np.eye(4)[identity.ravel()])
    reg=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=2,max_features=.8,random_state=18169)
    reg.fit(q.reshape(-1,q.shape[-1]),target.ravel())
    return pref.coef_[0],w,reg

def train(root):
    import csv
    def rows(path):
        with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    keys={r['image_id']:r for r in rows(root/'key.csv')}
    x=[];identity=[];q=[];target=[]
    for row in sorted(rows(root/'data.csv'),key=lambda r:r['image_id']):
        labels=[['proofread','model_1','model_2','model_3'].index(keys[row['image_id']][k]) for k in 'ABCD']
        if sorted(labels)!=list(range(4)):raise ValueError('Missing identity')
        paths=[root/row['label_'+k] for k in 'ABCD']
        image=root/row['image']
        x.append(read_frame(image,paths))
        identity.append(labels)
        ref,*models=[paths[i] for i in np.argsort(labels)]
        q.append(read_frame(image,models))
        h=np.array(Image.open(ref),dtype=np.uint8)
        scores=[]
        for path in models:
            m=np.array(Image.open(path),dtype=np.uint8)
            cm=np.bincount((5*h+m).ravel(),minlength=25).reshape(5,5)
            d=cm.diagonal();u=cm.sum(0)+cm.sum(1)-d
            scores.append((d/np.maximum(1,u)).sum()/max(1,(u>0).sum()))
        target.append(np.round(scores,7))
    return fit(*map(np.asarray,[x,identity,q,target]))

def predict(model,x):
    pref,w,reg=model
    if len(x)==3:
        return reg.predict(x),None
    score=normalized(x)@pref
    options=np.array(list(itertools.permutations(range(4))))
    top = score == score.max()
    if top.sum() > 1:
        return score, [None] * 4
    options=options[options[:,score.argmax()]==0]
    values=(x[:,:85]@w)[np.arange(4),options].sum(1)
    best = options[values == values.max()]
    if len(best) == 1:
        return score, best[0]
    return score, [col[0] if np.all(col == col[0]) else None for col in best.T]


def ranked_rows(paths, score, assignment):
    """Equal scores share competition rank. Never infer a tied source by position."""
    names = ['proofread', 'M1', 'M2', 'M3']
    for j in sorted(range(len(paths)), key=lambda i: (-score[i], str(paths[i]))):
        tied = np.count_nonzero(score == score[j]) > 1
        source = None if tied or assignment is None else assignment[j]
        yield dict(file=str(paths[j]), rank=1 + int((score > score[j]).sum()),
                   score=float(score[j]), tied=bool(tied),
                   identity=None if source is None else names[source])

if __name__=='__main__':
    import joblib
    parser=argparse.ArgumentParser(description='Train locally or rank an anonymous Dataset 3 candidate set.')
    cmd=parser.add_subparsers(dest='mode',required=True)
    t=cmd.add_parser('train');t.add_argument('dataset',type=Path);t.add_argument('output')
    r=cmd.add_parser('rank');r.add_argument('model',help='Use only your own trusted training output')
    r.add_argument('image');r.add_argument('masks',nargs='+')
    args=parser.parse_args()
    if args.mode=='train':
        joblib.dump(train(args.dataset),args.output,compress=3)
    else:
        if len(args.masks) not in (3,4):parser.error('Supply three model masks or four masks including one proofread.')
        score,assignment=predict(joblib.load(args.model),read_frame(args.image,args.masks))
        for row in ranked_rows(args.masks, score, assignment):
            print(json.dumps(row))
