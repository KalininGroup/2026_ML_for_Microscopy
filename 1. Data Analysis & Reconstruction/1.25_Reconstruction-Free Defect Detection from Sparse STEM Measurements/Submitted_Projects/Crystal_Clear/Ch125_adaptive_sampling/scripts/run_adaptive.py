"""Challenge 1.25 - adaptive-sampling batch run (rule detector, no ML, no retraining).

Random, block, FFT-targeted and adaptive sampling on the held-out test images of
split.csv, at the three block budgets k=1,2,3 (about 6, 12 and 17.5 % of pixels).
Each strategy measures exactly the same number of unique pixels as the block mask.

Time it on 2 test images:   python run_adaptive.py --data WSe2 --split split.csv --images 2
Full run (21 images):       python run_adaptive.py --data WSe2 --split split.csv --images all --jobs 4
WSe2 is the folder that contains image/ and bbox/. A stopped run continues where it
left off; delete the output folder to start again.
"""
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(_v,'1')
import argparse, json, platform, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import maximum_filter, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
TILE=256; STRIDE=2

# ---- Functions copied unchanged from Adaptive_Sampling_vs_FSHNet_NoML.ipynb ----
def read_image(path):
    with Image.open(path) as im: a=np.asarray(im.convert('F'),float)
    if a.ndim!=2 or min(a.shape)<32 or not np.isfinite(a).all(): raise ValueError('Invalid image')
    return a

def load_case(cases,key,tile=(0,0),full=False):
    p,b=cases[key]; a=read_image(p); h,w=a.shape
    rows=np.loadtxt(b,ndmin=2) if b.read_text().strip() else np.empty((0,5))
    if rows.shape[1]!=5 or not np.isfinite(rows).all() or np.any((rows[:,1:]<0)|(rows[:,1:]>1)): raise ValueError('Invalid YOLO annotations')
    gt=rows[:,1:3]*[w,h]-.5; side=(rows[:,3]*w+rows[:,4]*h)/2
    if full: return a,gt,side
    y,x=(int(tile[0])*TILE,int(tile[1])*TILE)
    if y+TILE>h or x+TILE>w: raise ValueError('Choose a tile within the image')
    ok=(gt[:,0]>=x-.5)&(gt[:,0]<x+TILE-.5)&(gt[:,1]>=y-.5)&(gt[:,1]<y+TILE-.5)
    return a[y:y+TILE,x:x+TILE].copy(),gt[ok]-[x,y],side[ok]

@dataclass
class Lattice:
    A: np.ndarray # columns = two direct lattice vectors in pixels
    spectrum: np.ndarray
    peaks: np.ndarray # reciprocal coordinates, cycles/pixel
    support: float

def discover_lattice(xy, values, shape, min_period=4, max_period=80):
    """Mask-aware mean removal and FFT peak discovery; assumes one dominant 2D lattice.
    Score candidate reciprocal bases using integer indexing of strong peaks.
    FFT of zero-filled mean-centered observations is a noisy spectrum, not a reconstruction.
    """
    h,w=shape; xy=np.asarray(xy,int); x,y=xy.T
    if len(values)<100: raise ValueError('Too few observations for lattice discovery')
    z=np.zeros(shape); z[y,x]=values-np.mean(values)
    S=np.abs(np.fft.fftshift(np.fft.fft2(z*np.outer(np.hanning(h),np.hanning(w)))))
    yy,xx=np.indices(shape); rad=np.hypot((xx-w//2)/w,(yy-h//2)/h)
    valid=(rad>=1/max_period)&(rad<=1/min_period)
    pk=np.argwhere(valid & (S==maximum_filter(S,5)))
    pk=sorted(pk,key=lambda p:S[tuple(p)],reverse=True)
    if len(pk)<4: raise ValueError('No sufficient reciprocal peaks')
    P=[]; W=[]; floor=np.median(S[valid])+1e-9
    for iy,ix in pk[:36]:
        if S[iy,ix]<5*floor or iy<1 or ix<1 or iy>=h-1 or ix>=w-1: continue
        # quadratic sub-bin refinement of log amplitude
        def offset(a,b,c):
            a,b,c=np.log(np.maximum([a,b,c],1e-9)); d=a-2*b+c
            return np.clip(.5*(a-c)/d,-.5,.5) if d<0 else 0.
        dx=offset(S[iy,ix-1],S[iy,ix],S[iy,ix+1]); dy=offset(S[iy-1,ix],S[iy,ix],S[iy+1,ix])
        g=np.array([(ix+dx-w//2)/w,(iy+dy-h//2)/h])
        if any(np.linalg.norm(g+p)<2/max(h,w) or np.linalg.norm(g-p)<2/max(h,w) for p in P): continue
        P.append(g); W.append(S[iy,ix])
    P=np.asarray(P); W=np.asarray(W)
    if len(P)<2: raise ValueError('Insufficient reliable nonredundant FFT peaks')
    strong=W>=.20*W.max(); P=P[strong]; W=W[strong]
    best=None
    for i in range(min(len(P),12)):
        for j in range(i+1,min(len(P),12)):
            G=np.stack([P[i],P[j]],axis=0); ang=abs(np.linalg.det(G))/(np.linalg.norm(G[0])*np.linalg.norm(G[1]))
            if ang<.25: continue
            c=P@np.linalg.inv(G); n=np.rint(c); err=np.linalg.norm((P-n@G)*[w,h],axis=1); good=(err<2)&(np.linalg.norm(n,axis=1)>0)
            support=W[good].sum()/W.sum(); score=support-.035*(np.linalg.norm(G[0])+np.linalg.norm(G[1]))/np.min(np.linalg.norm(P,axis=1))
            if best is None or score>best[0]: best=(score,G,n,good,support)
    if best is None or best[4]<.65: raise ValueError('No confident single 2D lattice; try more scout samples or local domains')
    _,G,n,good,support=best
    G=np.linalg.lstsq(n[good]*np.sqrt(W[good,None]),P[good]*np.sqrt(W[good,None]),rcond=None)[0]
    A=np.linalg.inv(G)
    return Lattice(A,S,P,support)

@dataclass
class Motif:
    A: np.ndarray
    template: np.ndarray
    coverage: np.ndarray
    peaks: np.ndarray # fractional (u,v)
    background: float

def learn_motif(xy, values, A, bins=40, peak_prominence=.16):
    """Fold measured pixels into a single periodic cell; robust clipping + normalized smoothing.
    This estimates a repeating reference motif, not individual missing experimental pixels.
    """
    uv=(np.asarray(xy)@np.linalg.inv(A).T)%1
    ix,iy=np.clip(np.floor(uv*bins).astype(int),0,bins-1).T; idx=iy*bins+ix
    vals=np.asarray(values,float); lo,hi=np.percentile(vals,[1,99]); vals=np.clip(vals,lo,hi)
    counts=np.bincount(idx,minlength=bins*bins).reshape(bins,bins); sums=np.bincount(idx,weights=vals,minlength=bins*bins).reshape(bins,bins)
    den=gaussian_filter(counts.astype(float),1.6,mode='wrap'); num=gaussian_filter(sums,1.6,mode='wrap'); T=num/np.maximum(den,1e-8)
    if np.mean(den>.15)<.8: raise ValueError('Insufficient folded cell coverage')
    bg=np.percentile(T,10); thresh=bg+peak_prominence*(T.max()-bg)
    cand=np.argwhere((T==maximum_filter(T,5,mode='wrap'))&(T>thresh)&(den>.15)); cand=sorted(cand,key=lambda p:T[tuple(p)],reverse=True)
    peaks=[]
    for y,x in cand:
        p=np.array([(x+.5)/bins,(y+.5)/bins]);
        # periodic real-space spacing; reject duplicate/noisy maxima
        if any(min(np.linalg.norm(A@(p-q+[i,j])) for i in [-1,0,1] for j in [-1,0,1])<2.5 for q in peaks): continue
        peaks.append(p)
    if not peaks or len(peaks)>20: raise ValueError('Motif unresolved or too complex; inspect folded cell')
    return Motif(A,T,den,np.asarray(peaks),bg)

def make_sites(motif,shape,margin=3):
    h,w=shape; A=motif.A; corners=np.array([[0,0],[w,0],[0,h],[w,h]])@np.linalg.inv(A).T
    low=np.floor(corners.min(0)).astype(int)-2; high=np.ceil(corners.max(0)).astype(int)+2
    a,b=np.meshgrid(np.arange(low[0],high[0]+1),np.arange(low[1],high[1]+1)); cells=np.c_[a.ravel(),b.ravel()]
    sites=((cells[:,None,:]+motif.peaks[None,:,:])@A.T).reshape(-1,2); types=np.tile(np.arange(len(motif.peaks)),len(cells))
    ok=(sites[:,0]>=margin)&(sites[:,0]<w-margin)&(sites[:,1]>=margin)&(sites[:,1]<h-margin)
    return sites[ok],types[ok]

def ref_at(motif, xy):
    uv=(np.asarray(xy)@np.linalg.inv(motif.A).T)%1
    b=motif.template.shape[0]
    return map_coordinates(motif.template, [uv[:,1]*b-.5,uv[:,0]*b-.5], order=1, mode='grid-wrap')

def score_model(xy, values, model, threshold, min_points=2):
    sites,types=model['sites'],model['types']; motif=model['motif']; N=len(sites)
    radius=max(1.5,.44*model['spacing']); d,idx=cKDTree(sites).query(xy)
    reference=ref_at(motif,xy)-motif.background
    contrast=max(float(motif.template.max()-motif.background),1e-6)
    good=(d<=radius)&(reference>.15*contrast)
    ix=idx[good]; r=reference[good]; v=values[good]-motif.background
    den=np.bincount(ix,weights=r*r,minlength=N); num=np.bincount(ix,weights=r*v,minlength=N); count=np.bincount(ix,minlength=N)
    ratio=np.divide(num,den,out=np.full(N,np.nan),where=(den>0)&(count>=min_points))
    score=np.full(N,np.nan)
    for t in np.unique(types):
        use=(types==t)&np.isfinite(ratio)
        if use.sum()<8: continue
        med=np.median(ratio[use]); mad=1.4826*np.median(abs(ratio[use]-med)); score[use]=(med-ratio[use])/max(mad,.08)
    return dict(scores=score,count=count,ratio=ratio,coverage=float(np.isfinite(score).mean()))

def stencil_for(spacing):
    d=max(1,int(round(.22*spacing)));e=max(d+1,int(round(.37*spacing)))
    a=np.array([[0,0],[d,0],[-d,0],[0,d],[0,-d],[d,d],[-d,d],[d,-d],[-d,-d],[e,0],[-e,0],[0,e],[0,-e]],int)
    return a[np.argsort(np.linalg.norm(a,axis=1),kind='stable')]

def choose_targeted(mask, model, state, n, rng, adaptive=False, explore=.15, threshold=3.):
    """Return unique unmeasured integer coordinates. The full image is NOT an argument."""
    h,w=mask.shape; n=min(n,int((~mask).sum()));
    if n<=0: return np.empty((0,2),int)
    used=mask.copy(); out=[]
    def add_random(k):
        avail=np.flatnonzero(~used.ravel()); ids=rng.choice(avail,min(k,len(avail)),replace=False)
        y,x=np.unravel_index(ids,(h,w)); used[y,x]=True; out.extend(zip(x,y))
    add_random(round(explore*n))
    sites=model['sites']; fixed=rng.random(len(sites)); order=np.argsort(fixed)
    if adaptive and state is not None:
        count=state['count']; score=state['scores']; near=np.where(np.isfinite(score),np.exp(-abs(np.nan_to_num(score)-threshold)),1.)
        order=np.argsort(-(2/(1+count)+near+.01*fixed))
    # First pass across all sites at one offset before proceeding to next offset.
    for off in stencil_for(model['spacing']):
        rem=n-len(out)
        if rem<=0:break
        p=np.rint(sites[order]+off).astype(int); x,y=p.T; ok=(x>=0)&(x<w)&(y>=0)&(y<h); p=p[ok]
        if len(p)==0:continue
        x,y=p.T; p=p[~used[y,x]]
        if len(p)==0:continue
        _,first=np.unique(p[:,1]*w+p[:,0],return_index=True); p=p[np.sort(first)][:rem]
        x,y=p.T; used[y,x]=True; out.extend(map(tuple,p))
    add_random(n-len(out))
    return np.asarray(out,int).reshape(-1,2)

class MaskAcquisition:
    def __init__(self,source):
        self.__source=np.asarray(source,float).copy();self.shape=self.__source.shape;self.mask=np.zeros(self.shape,bool);self.readings=np.full(self.shape,np.nan)
    def acquire(self,xy):
        xy=np.asarray(xy,int).reshape(-1,2);x,y=xy.T;h,w=self.shape
        if np.any((x<0)|(x>=w)|(y<0)|(y>=h)):raise ValueError('Out of bounds')
        if len(np.unique(y*w+x))!=len(xy) or np.any(self.mask[y,x]):raise ValueError('Duplicate measurement')
        self.readings[y,x]=self.__source[y,x];self.mask[y,x]=True
    def snapshot(self):
        y,x=np.nonzero(self.mask);v=self.readings[y,x].copy();assert np.isfinite(v).all() and np.isnan(self.readings[~self.mask]).all();return np.c_[x,y].astype(float),v
    def random_points(self,n,rng):
        avail=np.flatnonzero(~self.mask.ravel());ids=rng.choice(avail,min(n,len(avail)),replace=False);y,x=np.unravel_index(ids,self.shape);return np.c_[x,y]
    @property
    def count(self):return int(self.mask.sum())

def prepare_global(xy,v,shape):
    lattice=discover_lattice(xy,v,shape); motif=learn_motif(xy,v,lattice.A)
    sites,types=make_sites(motif,shape,margin=0)
    if len(sites)<5: raise ValueError('Too few sites')
    spacing=float(np.median(cKDTree(sites).query(sites,k=2)[0][:,1]))
    if spacing<2.5: raise ValueError('Projected sites not resolved reliably')
    return dict(lattice=lattice,motif=motif,sites=sites,types=types,spacing=spacing)

def random_mask(shape,n,seed):
    m=np.zeros(np.prod(shape),bool); m[np.random.default_rng(seed).permutation(len(m))[:n]]=True
    return m.reshape(shape)

def block_passes(shape,k,seed):
    """Four independent passes of k distinct positions per 8x8 block; overlaps counted as repeated visits."""
    h,w=shape
    if h%8 or w%8 or k not in (1,2,3): raise ValueError('Requires dimensions divisible by 8 and k=1,2,3')
    rng=np.random.default_rng(seed); out=np.zeros((4,h,w),bool)
    yy,xx=np.indices((h//8,w//8)); yy=yy.ravel()*8; xx=xx.ravel()*8
    for p in range(4):
        idx=np.argsort(rng.random((len(yy),64)),axis=1)[:,:k]
        out[p,yy[:,None]+idx//8,xx[:,None]+idx%8]=True
    return out

def plan(source,policy,budget,seed,scout_pct=2.,rounds=3,explore=.15,site_threshold=3.,min_points=2):
    """Only acquisition closure sees source; planner accepts observations, not hidden intensities or labels."""
    t=time.perf_counter(); acq=MaskAcquisition(source); h,w=acq.shape
    rng=np.random.default_rng(seed); model=None; state=None; events=[]; stages=[]; passes=None
    if policy=='block':
        passes=block_passes(acq.shape,int(budget),seed); m=passes.any(0); y,x=np.nonzero(m); acq.acquire(np.c_[x,y]); stages.append(m.copy()); events.append('4 block passes; unique budget measured, repeats counted')
    else:
        if not 0<budget<=100: raise ValueError('Budget must be in (0,100]')
        target=int(round(h*w*budget/100)); target=max(1,min(target,h*w))
        scout=min(target,max(1,round(h*w*scout_pct/100)))
        acq.acquire(acq.random_points(scout,rng)); stages.append(acq.mask.copy()); events.append(f'scout {scout} readings')
        for goal in np.unique(np.linspace(scout,target,max(1,rounds)+1,dtype=int))[1:]:
            xy,v=acq.snapshot(); need=int(goal-acq.count)
            if policy!='random' and model is None:
                try: model=prepare_global(xy,v,acq.shape)
                except (ValueError,np.linalg.LinAlgError) as e: events.append('Lattice fallback: '+str(e))
            if policy=='random' or model is None: pts=acq.random_points(need,rng)
            else:
                if policy=='adaptive': state=score_model(xy,v,model,site_threshold,min_points)
                pts=choose_targeted(acq.mask,model,state,need,rng,adaptive=policy=='adaptive',explore=explore,threshold=site_threshold)
            acq.acquire(pts); stages.append(acq.mask.copy())
        assert acq.count==target
    xy,v=acq.snapshot()
    assert np.isnan(acq.readings[~acq.mask]).all()
    assert all(np.all(~a|b) for a,b in zip(stages,stages[1:]))
    return dict(mask=acq.mask.copy(),readings=acq.readings.copy(),xy=xy,v=v,stages=stages,model=model,events=events,passes=passes,settings=dict(policy=policy,budget=budget,seed=seed,scout_pct=scout_pct,rounds=rounds,explore=explore,site_threshold=site_threshold,min_points=min_points),visits=int(passes.sum()) if passes is not None else acq.count,plan_s=time.perf_counter()-t)

def lattice_fit(yy, xx, v, shape, kmax=36, step=6, max_rows=12000):
    H, W = shape
    if len(v) > max_rows:
        s = np.random.default_rng(0).choice(len(v), max_rows, replace=False); yy, xx, v = yy[s], xx[s], v[s]
    def poly(y, x):
        y = y/H-.5; x = x/W-.5; return np.stack([np.ones_like(y), y, x, y*y, x*x, x*y], -1)
    def design(y, x, fr):
        y = np.asarray(y, float); x = np.asarray(x, float); P = poly(y, x)
        if not len(fr): return P
        ph = 2*np.pi*(y[..., None]*fr[:, 0] + x[..., None]*fr[:, 1])
        return np.concatenate([P, np.cos(ph), np.sin(ph)], -1)
    n = len(v); kmax = int(min(kmax, n//15)); fr = np.zeros((0, 2))
    def solve(fr):
        A = design(yy, xx, fr); lam = np.r_[np.zeros(6)+1e-6, np.full(A.shape[1]-6, 1e-3)]*n
        return A, np.linalg.solve(A.T@A + np.diag(lam), A.T@v)
    A, c = solve(fr); N0, N1 = 2*H, 2*W
    fy = np.fft.fftfreq(N0)[:, None]; fx = np.fft.rfftfreq(N1)[None]
    ok = (np.hypot(fy, fx) > 3/min(H, W)) & (np.hypot(fy, fx) < .35)
    while len(fr) < kmax:
        z = np.zeros((N0, N1)); z[yy, xx] = v - A@c
        P = np.abs(np.fft.rfft2(z))*ok; new = []
        for _ in range(min(step, kmax-len(fr))):
            i, j = np.unravel_index(P.argmax(), P.shape); new.append([fy[i, 0], fx[0, j]])
            P[np.ix_(np.arange(i-2, i+3) % N0, np.arange(max(j-2, 0), min(j+3, P.shape[1])))] = 0
        fr = np.vstack([fr, new]); A, c = solve(fr)
    return lambda y, x: design(y, x, fr)@c

def tile_slices(shape):
    h,w=shape
    for y in range(0,h,TILE):
        for x in range(0,w,TILE):
            if min(h-y,w-x)>=32: yield y,x,slice(y,min(h,y+TILE)),slice(x,min(w,x+TILE))

def evaluate(pred,truth,tolerance=3.5):
    pred=np.asarray(pred,float).reshape(-1,2);truth=np.asarray(truth,float).reshape(-1,2);n,m=len(truth),len(pred)
    if n and m:
        d=np.linalg.norm(truth[:,None,:]-pred[None,:,:],axis=2);penalty=(n+1)*(tolerance+1);cost=np.c_[np.where(d<=tolerance,d,2*penalty),np.full((n,n),penalty)];i,j=linear_sum_assignment(cost);keep=j<m;i,j=i[keep],j[keep];err=d[i,j]
    else:i=j=np.empty(0,int);err=np.empty(0)
    tp=len(err);fp=m-tp;fn=n-tp;p=tp/m if m else 0.;r=tp/n if n else 0.
    return dict(tp=tp,fp=fp,fn=fn,precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,errors=err,mt=i,mp=j)

def residual_score(yy,xx,v,shape,box=7.):
    """Team short-check matched statistic: negative pooled normalized residual.
    Only measured positions enter the fit and residuals. No full crystal image.
    Zero arrays are masked sums, not estimated missing intensities.
    """
    if len(v)<15:raise ValueError('Too few readings for periodic fit')
    v=(v-np.median(v))/(np.subtract(*np.percentile(v,[84,16]))/2+1e-9)
    f=lattice_fit(yy,xx,v,shape)
    ref=np.concatenate([f(a,b) for a,b in zip(np.array_split(yy,8),np.array_split(xx,8))])
    r=v-ref
    noise=1.4826*np.median(np.abs(r-np.median(r)))+1e-6
    r=np.clip(r/noise,-8,8)
    Z=np.zeros(shape); M=np.zeros(shape); Z[yy,xx]=r; M[yy,xx]=1
    g=lambda a,s:gaussian_filter(a,s,mode='constant')[::STRIDE,::STRIDE]
    s=.32*box
    score=-g(Z,s)/np.sqrt(g(M,s/np.sqrt(2))/(4*np.pi*s*s)+1e-9)
    return score,g(M,.5*box)

def detect(readings,mask,threshold=3.,box=7.,coverage_gate=.01):
    """The SAME detector/settings for all direct and reconstructed inputs.
    Coverage is local density gate, not calibrated classifier confidence.
    A failed tile contributes no detections; its labels remain false negatives.
    """
    assert np.isnan(readings[~mask]).all() and np.isfinite(readings[mask]).all()
    detections=[]; good=total=0; warnings=[]
    for y0,x0,ys,xs in tile_slices(mask.shape):
        m=mask[ys,xs]; a=readings[ys,xs]; yy,xx=np.nonzero(m)
        total+=int(np.ceil(m.shape[0]/STRIDE)*np.ceil(m.shape[1]/STRIDE))
        try:
            z,c=residual_score(yy,xx,a[yy,xx],m.shape,box)
            judged=c>=coverage_gate; good+=judged.sum()
            s=gaussian_filter(z,.8); rad=max(1,int(round(.5*box/STRIDE)))
            py,px=np.nonzero((s==maximum_filter(s,2*rad+1))&(s>=threshold)&judged)
            detections.append(np.c_[px*STRIDE+x0,py*STRIDE+y0,s[py,px]])
        except (ValueError,np.linalg.LinAlgError) as e:
            warnings.append(f'tile {y0},{x0}: {e}')
    return np.vstack(detections) if detections else np.empty((0,3)), float(good/total) if total else 0., warnings

def block_observations(source,passes):
    t=time.perf_counter();p=np.asarray(passes,bool)
    if p.shape!=(4,*source.shape):raise ValueError('Expected four pass masks of native image shape')
    if not p.any():raise ValueError('Empty block input')
    acq=MaskAcquisition(source);y,x=np.nonzero(p.any(0));acq.acquire(np.c_[x,y]);xy,v=acq.snapshot()
    return dict(mask=acq.mask,readings=acq.readings,xy=xy,v=v,stages=list(np.logical_or.accumulate(p,axis=0)),model=None,events=['four supplied/generated block passes'],passes=p,visits=int(p.sum()),plan_s=time.perf_counter()-t)

# ---- Batch driver ----
# Fixed settings: the notebook defaults, identical for every strategy. Not tuned on test images.
SETTINGS=dict(scout=2.,rounds=3,explore=.15,threshold=3.,box=7.,tolerance=3.5,gate=.01)
POLICIES=[('random','Random'),('block','Block'),('atomic','FFT-targeted'),('adaptive','Adaptive')]

def run_job(image_id,image_path,bbox_path,seed,budgets,part):
    """One image, one seed: all budgets x all strategies. Labels are used only for scoring."""
    S=SETTINGS; t0=time.perf_counter()
    source,truth,_=load_case({image_id:(Path(image_path),Path(bbox_path))},image_id,full=True)
    load_s=time.perf_counter()-t0; rows=[]
    for k in budgets:
        passes=block_passes(source.shape,k,seed); n=int(passes.any(0).sum()); pct=100*n/source.size
        for policy,name in POLICIES:
            t=time.perf_counter()
            o=block_observations(source,passes) if policy=='block' else plan(source,policy,pct,seed,S['scout'],S['rounds'],S['explore'])
            t1=time.perf_counter(); m=o['mask']
            assert int(m.sum())==n, 'strategies must use the same number of pixels'
            d,cov,warn=detect(o['readings'],m,S['threshold'],S['box'],S['gate']); t2=time.perf_counter()
            ev=evaluate(d[:,:2],truth,S['tolerance'])
            rows.append(dict(image_id=image_id,seed=seed,k=k,strategy=name,measured_pct=pct,unique_pixels=n,visits=o['visits'],
                labels=len(truth),**{q:ev[q] for q in ('tp','fp','fn','precision','recall','f1')},
                loc_mean_px=float(ev['errors'].mean()) if len(ev['errors']) else np.nan,
                coverage=cov,plan_s=t1-t,detect_s=t2-t1,
                lattice_fallback=any('fallback' in e for e in o['events']),warnings='; '.join(warn)))
    df=pd.DataFrame(rows); df['job_s']=time.perf_counter()-t0; df['load_s']=load_s
    tmp=Path(str(part)+'.tmp'); df.to_csv(tmp,index=False); os.replace(tmp,part)
    return image_id,seed,float(df.job_s.iloc[0])

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data',required=True,help='WSe2 folder with image/ and bbox/')
    p.add_argument('--split',required=True,help='results/split.csv')
    p.add_argument('--out',default='results_adaptive')
    p.add_argument('--images',default='2',help="'all', or the first N test images (default 2)")
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--budgets',type=int,nargs='+',default=[1,2,3],choices=[1,2,3],help='k per 8x8 block and pass')
    p.add_argument('--jobs',type=int,default=1,help='parallel processes')
    a=p.parse_args()
    sp=pd.read_csv(a.split); test=[g.split()[-1] for g in sp.loc[sp.split=='test','group']]; total=len(test)
    ids=test if a.images=='all' else test[:int(a.images)]
    data=Path(a.data); out=Path(a.out); parts=out/'parts'; parts.mkdir(parents=True,exist_ok=True)
    cfg=dict(SETTINGS,budgets_k=a.budgets); f=out/'run.json'
    if f.exists() and json.loads(f.read_text())['settings']!=cfg: raise SystemExit(f'{out} holds a run with other settings; use a new --out')
    f.write_text(json.dumps(dict(settings=cfg,seeds=a.seeds,images=ids,python=platform.python_version(),machine=platform.platform()),indent=2))
    todo=[]; files=[]
    for i in ids:
        img,box=data/'image'/f'{i}.png',data/'bbox'/f'{i}.txt'
        if not img.exists() or not box.exists(): raise SystemExit(f'Missing image or labels for test image {i} in {data}')
        for s in a.seeds:
            part=parts/f'{i}_seed{s}.csv'; files.append(part)
            if not part.exists(): todo.append((i,str(img),str(box),s,a.budgets,str(part)))
    print(f'{len(ids)} of {total} test images ({", ".join(ids)}), {len(a.seeds)} seeds; {len(todo)} jobs to do, {len(files)-len(todo)} already done',flush=True)
    t=time.perf_counter()
    def show(r,j): print(f'[{j}/{len(todo)}] image {r[0]} seed {r[1]}: {r[2]:.1f} s   elapsed {(time.perf_counter()-t)/60:.1f} min',flush=True)
    if a.jobs==1:
        for j,x in enumerate(todo,1): show(run_job(*x),j)
    else:
        with ProcessPoolExecutor(a.jobs) as ex:
            for j,q in enumerate(as_completed([ex.submit(run_job,*x) for x in todo]),1): show(q.result(),j)
    wall=time.perf_counter()-t
    df=pd.concat([pd.read_csv(q,dtype={'image_id':str}) for q in files],ignore_index=True); df.to_csv(out/'adaptive_results.csv',index=False)
    per=df.drop_duplicates(['image_id','seed']).groupby('image_id',sort=False).job_s.sum()
    print('\nCompute time per image (all seeds, budgets, strategies):'); print(per.round(1).to_string())
    print(f'Mean {per.mean():.1f} s per image.')
    if todo: print(f'This run: {wall/60:.1f} min. Estimate for all {total} test images with --jobs {a.jobs}: {wall/len(todo)*len(a.seeds)*total/60:.0f} min')
    print('\nMean F1 over these images and seeds:'); print(df.pivot_table(index='strategy',columns='k',values='f1',sort=False).round(3).to_string())
    print('\nSaved:',out/'adaptive_results.csv')

if __name__=='__main__': main()
