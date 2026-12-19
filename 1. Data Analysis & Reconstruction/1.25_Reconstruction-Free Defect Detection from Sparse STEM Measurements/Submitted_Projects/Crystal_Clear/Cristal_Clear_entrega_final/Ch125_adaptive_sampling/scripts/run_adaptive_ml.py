"""Challenge 1.25 - adaptive-sampling comparison with the team's trained ML model.

No retraining: uses results/model_direct_fsh1..3.joblib (trained on block masks) on the same
random / block / FFT-targeted / adaptive masks as run_adaptive.py. One score threshold per
strategy and budget is chosen on the validation images (best F1), then applied once to the
test images. The rule score with a validation-chosen threshold is saved as a second check.

python run_adaptive_ml.py --data WSe2 --results "results (1)/results" --jobs 4
Needs run_adaptive.py in the same folder. A stopped run continues where it left off.
Then: python plot_adaptive.py results_adaptive_ml
"""
import os
for _v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(_v,'1')
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
import run_adaptive as ra
TILE=256; STRIDE=2; BOX=7.000064; TOL=BOX/2     # from the team run.json
POLICIES=ra.POLICIES

# ---- Functions copied unchanged from Ch125_complete_solution.ipynb ----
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

def evidence(yy, xx, v, shape):
    # features on a coarse grid of candidate positions, from readings only
    v = (v-np.median(v))/(np.subtract(*np.percentile(v, [84, 16]))/2 + 1e-9)
    f = lattice_fit(yy, xx, v, shape); r = v - np.concatenate([f(a, b) for a, b in zip(np.array_split(yy, 8), np.array_split(xx, 8))])
    noise = 1.4826*np.median(np.abs(r-np.median(r))) + 1e-6; r = np.clip(r/noise, -8, 8)
    Z = np.zeros(shape); M = np.zeros(shape); Z[yy, xx] = r; M[yy, xx] = 1
    g = lambda a, s: gaussian_filter(a, s, mode="constant")[::STRIDE, ::STRIDE]
    feats, zs = [], {}
    for k in (.2, .32, .5, .9):
        s = k*BOX; num = g(Z, s); den = g(M, s); var = g(M, s/np.sqrt(2))/(4*np.pi*s*s)
        z = num/np.sqrt(var+1e-9); zs[k] = z; feats += [z, num/(den+1e-4)]
    # misfit weighted by how bright the perfect crystal should be: a missing atom removes light where an atom belongs
    fo = np.concatenate([f(a, c) for a, c in zip(np.array_split(yy, 8), np.array_split(xx, 8))]); w = np.clip(fo-np.median(fo), 0, None)
    N = np.zeros(shape); D = np.zeros(shape); N[yy, xx] = r*w; D[yy, xx] = w*w; s = .35*BOX
    feats += [g(N, s)/(g(D, s)+1e-3), g(N, s)/np.sqrt(g(D, s/np.sqrt(2))+1e-6)]
    gy, gx = np.mgrid[0:shape[0]:STRIDE, 0:shape[1]:STRIDE]
    b = np.stack([f(a, c) for a, c in zip(gy, gx)])       # expected perfect-crystal value at candidates (a feature, not an image)
    feats += [b, b/noise, g(M, .5*BOX), np.full(b.shape, noise)]
    q = BOX/STRIDE; lo = gaussian_filter(b, 1.5*q); sd = np.sqrt(gaussian_filter((b-lo)**2, 1.5*q))+1e-6; dy, dx = np.gradient(b); z = zs[.32]
    feats += [(b-lo)/sd, np.hypot(dy, dx)/sd, z-gaussian_filter(z, 1.2*q), z+maximum_filter(-z, int(round(q)) | 1), zs[.2]-zs[.5]]
    return np.stack(feats, -1).astype("f4"), -zs[.32]      # second output: rule-based score (missing atoms are darker)

def score(clf, X): return clf.decision_function(X.reshape(-1, X.shape[-1])).reshape(X.shape[:2])

def peaks(s, min_score, top=60):
    r = max(1, int(round(.5*BOX/STRIDE))); s = gaussian_filter(s, .8)
    p = (s == maximum_filter(s, 2*r+1)) & (s > min_score); y, x = np.nonzero(p); o = np.argsort(-s[y, x])[:top]
    return np.c_[x[o]*STRIDE, y[o]*STRIDE, s[y, x][o]]

def match(det, gt):
    if not len(det) or not len(gt): return []
    D = np.hypot(det[:, None, 0]-gt[None, :, 0], det[:, None, 1]-gt[None, :, 1])
    i, j = linear_sum_assignment(np.where(D <= TOL, D, 1e6)); return [(a, b, D[a, b]) for a, b in zip(i, j) if D[a, b] <= TOL]

# ---- Driver ----
def read_image(data,i): return np.asarray(Image.open(Path(data)/'image'/f'{i}.png').convert('L')).astype('f4')

def read_truth(data,i,shape):
    """Box centres in pixels, same convention as the team notebook."""
    h,w=shape; r=np.loadtxt(Path(data)/'bbox'/f'{i}.txt',ndmin=2); return np.c_[r[:,1]*w,r[:,2]*h]

def run_job(i,data,models,seed,part):
    t0=time.perf_counter(); img=read_image(data,i); rows=[]; S=ra.SETTINGS
    for k in (1,2,3):
        clf=joblib.load(Path(models)/f'model_direct_fsh{k}.joblib')
        passes=ra.block_passes(img.shape,k,seed); n=int(passes.any(0).sum()); pct=100*n/img.size
        for policy,name in POLICIES:
            m=passes.any(0) if policy=='block' else ra.plan(img,policy,pct,seed,S['scout'],S['rounds'],S['explore'])['mask']
            assert int(m.sum())==n
            for y in range(0,img.shape[0],TILE):
                for x in range(0,img.shape[1],TILE):
                    mm=m[y:y+TILE,x:x+TILE]; yy,xx=np.nonzero(mm)
                    X,z=evidence(yy,xx,img[y:y+TILE,x:x+TILE][yy,xx].astype(float),mm.shape)
                    for det,d in (('ml',peaks(score(clf,X),-20)),('rule',peaks(z,0))):
                        rows.append(pd.DataFrame(dict(k=k,strategy=name,detector=det,ty=y,tx=x,x=d[:,0],y=d[:,1],score=d[:,2],n=n)))
    df=pd.concat(rows,ignore_index=True); tmp=str(part)+'.tmp'; df.to_pickle(tmp); os.replace(tmp,part)
    return i,seed,time.perf_counter()-t0

def tile_counts(groups,truth,thr):
    c=np.zeros(3)
    for (ty,tx),g in truth.items():
        d=groups.get((ty,tx),np.zeros((0,3))); d=d[d[:,2]>=thr]; m=len(match(d,g)); c+=(m,len(d)-m,len(g)-m)
    return c
f1=lambda c:2*c[0]/max(2*c[0]+c[1]+c[2],1e-9)

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data',required=True); p.add_argument('--results',required=True,help='team results folder with split.csv and model_direct_fsh*.joblib')
    p.add_argument('--out',default='results_adaptive_ml'); p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]); p.add_argument('--jobs',type=int,default=1)
    a=p.parse_args(); out=Path(a.out); parts=out/'parts'; parts.mkdir(parents=True,exist_ok=True)
    sp=pd.read_csv(Path(a.results)/'split.csv'); ids={r:[g.split()[-1] for g in sp.loc[sp.split==r,'group']] for r in ('val','test')}
    jobs=[(i,a.data,a.results,s,str(parts/f'{i}_seed{s}.pkl')) for r in ('val','test') for s in a.seeds for i in ids[r]]
    todo=[j for j in jobs if not Path(j[4]).exists()]; t=time.perf_counter(); print(len(todo),'of',len(jobs),'jobs to do',flush=True)
    with ProcessPoolExecutor(a.jobs) as ex:
        for q,f in enumerate(as_completed([ex.submit(run_job,*j) for j in todo]),1):
            r=f.result(); print(f'[{q}/{len(todo)}] image {r[0]} seed {r[1]}: {r[2]:.0f} s   elapsed {(time.perf_counter()-t)/60:.1f} min',flush=True)
    truth={}
    for i in ids['val']+ids['test']:
        g=read_truth(a.data,i,(1024,1024)); truth[i]={(y,x):g[(g[:,0]>=x)&(g[:,0]<x+TILE)&(g[:,1]>=y)&(g[:,1]<y+TILE)]-[x,y] for y in range(0,1024,TILE) for x in range(0,1024,TILE)}
    D={}; N={}
    for i,_,_,s,part in jobs:
        for key,g in pd.read_pickle(part).groupby(['detector','k','strategy']):
            N[i,s,key[1]]=int(g.n.iloc[0]); D[(i,s)+key]={kk:v[['x','y','score']].to_numpy() for kk,v in g.groupby(['ty','tx'])}
    for det in ('ml','rule'):
        rows=[]
        for k in (1,2,3):
            for _,name in POLICIES:
                val=[(D.get((i,s,det,k,name),{}),truth[i]) for i in ids['val'] for s in a.seeds]
                sc=np.concatenate([v[:,2] for g,_ in val for v in g.values()]); cand=np.unique(np.quantile(sc,np.linspace(0,1,80)))
                F=[f1(sum(tile_counts(g,tt,th) for g,tt in val)) for th in cand]; b=int(np.argmax(F)); thr=cand[b]
                for i in ids['test']:
                    for s in a.seeds:
                        c=tile_counts(D.get((i,s,det,k,name),{}),truth[i],thr); n=N[i,s,k]
                        rows.append(dict(image_id=i,seed=s,k=k,strategy=name,measured_pct=100*n/1024**2,unique_pixels=n,tp=int(c[0]),fp=int(c[1]),fn=int(c[2]),f1=f1(c),threshold=thr,val_f1=F[b]))
        o=out if det=='ml' else Path(str(out).replace('_ml','')+'_rule_valthr'); o.mkdir(exist_ok=True); pd.DataFrame(rows).to_csv(o/'adaptive_results.csv',index=False)
        label='team ML model (not retrained), threshold chosen on 11 validation images' if det=='ml' else 'rule detector, threshold chosen on 11 validation images'
        (o/'run.json').write_text(json.dumps(dict(detector=label,seeds=a.seeds,validation=ids['val'],test=ids['test']),indent=2)); print('Saved',o/'adaptive_results.csv')

if __name__=='__main__': main()
