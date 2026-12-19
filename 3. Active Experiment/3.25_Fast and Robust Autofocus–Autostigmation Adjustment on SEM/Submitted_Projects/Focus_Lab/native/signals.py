"""Per-image features and training-only offset fits. No volume-wide normalization."""
from pathlib import Path
import numpy as np
import cv2
import os,json,csv
cv2.setNumThreads(1)
HERE=Path(__file__).resolve().parent
WORK=Path(os.environ['NATIVE_WORK'])
DATA=Path(os.environ['SEM_DATA'])
UP=Path(os.environ['KG_UP'])
FOLDS=json.loads((UP/'configs/folds_cv5.json').read_text())['folds']
VOLS=sorted(v for f in FOLDS for v in f['val'])
with (DATA/'volumes.csv').open(encoding='utf-8-sig') as f:
    DATES={r['volume_id']:r['acquired_date'] for r in csv.DictReader(f)}
DATESPLIT=[dict(fold=i+5,train=[v for v in VOLS if DATES[v]!=d],
                val=[v for v in VOLS if DATES[v]==d]) for i,d in enumerate(sorted(set(DATES.values())))]

def optics(im):
    x=im.astype(np.float32)
    rows=[]
    for i in range(4):
        dx=cv2.Sobel(x,cv2.CV_32F,1,0,ksize=3)
        dy=cv2.Sobel(x,cv2.CV_32F,0,1,ksize=3)
        xx,yy,xy=[cv2.mean(a)[0] for a in (dx*dx,dy*dy,dx*dy)]
        rows.extend(np.log(np.maximum(1e-6,[xx,yy,.5*(xx+yy)+xy,.5*(xx+yy)-xy])))
        if i<3:x=cv2.pyrDown(x)
    return np.array(rows)

def one(im):
    from sem_fastgym.features import fft_polar_features,DEFAULT_POLAR_CONFIG
    a=np.asarray(im).squeeze()
    ft=np.array(fft_polar_features(a,polar=DEFAULT_POLAR_CONFIG),dtype=np.float32)
    return combine(optics(a),ft)

def combine(x,ft):
    scale=np.logaddexp(x[...,0::4],x[...,1::4])
    return np.concatenate([scale.mean(-1,keepdims=True),x,np.log(np.maximum(1e-12,ft.astype(float)))],axis=-1)

def read(v):
    with np.load(WORK/'signals'/(v+'.npz')) as f:
        return f['values']

def build(v):
    from sem_fastgym.oob_synth import GridImages,GridSynth,load_bundled_fit
    from sem_fastgym.features import fft_polar_features,DEFAULT_POLAR_CONFIG
    import hashlib
    out=WORK/'signals'/(v+'.npz')
    out.parent.mkdir(exist_ok=True,parents=True)
    gi=GridImages(DATA,v,cache_size=1500)
    h=int(gi.half[0])
    m=h+2
    syn=GridSynth(gi,load_bundled_fit(v,expected_n_images=len(gi.offsets())-1))
    cached=Path(os.environ.get('SEM_WORK',WORK))/'cache'/(v+'.npz')
    feat=Path(os.environ.get('KG_TRAIN',UP))/'outputs/feature_tables'
    raw=feat/'oob_beam_lmin_ptot/raw'/(v+'.npz')
    interior=feat/'lmin_ptot'/(v+'.npz')
    if cached.is_file() and raw.is_file() and interior.is_file():
        with np.load(cached) as grid,np.load(raw) as o,np.load(interior) as ii:
            assert h==int(grid['h']) and int(o['margin'])==3
            f=o['features'][1:-1,1:-1,1:-1].copy()
            f[2:-2,2:-2,2:-2]=ii['features']
            values=combine(grid['x'],f)
            for p in [(0,0,0),(h,1,-1),(-h-1,0,1),(h+2,1,-2)]:
                im=syn.frame(p)[0]
                idx=tuple(j+m for j in p)
                assert hashlib.sha256(im.tobytes()).hexdigest()==grid['hashes'][idx].decode()
                np.testing.assert_allclose(one(im),values[idx],rtol=1e-6,atol=1e-5)
    else:
        values=np.empty((2*m+1,)*3+(19,))
        for i in np.ndindex(values.shape[:3]):
            values[i]=one(syn.frame(tuple(j-m for j in i))[0])
    assert np.isfinite(values).all()
    np.savez(out,values=values)
    return v

def stencil(a,r):
    # Six signed responses at unit offset. Features are relative to the pivot.
    n=a.shape[0]//2
    p=np.indices((2*r+1,)*3).reshape(3,-1).T-r
    q=p+n
    base=a[tuple(q.T)][:,1:]
    probes=[a[tuple((q+sign*axis).T)][:,1:] - base for axis in np.eye(3,dtype=int) for sign in (-1,1)]
    return np.concatenate(probes,axis=1), -p

def fit(fold,mode='full'):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    cols=[]
    for v in fold['train']:
        a=read(v)
        h=a.shape[0]//2-2
        cols.append(stencil(scalar_frame(a) if mode=='scalar' else a,h-int(mode!='augmented')))
    x,y=[np.concatenate(c) for c in zip(*cols)]
    ss=StandardScaler().fit(x)
    # The target is the signed corrective displacement, in grid units.
    model=MLPRegressor(hidden_layer_sizes=(64,32),activation='tanh',solver='adam',
            batch_size=256,learning_rate_init=.003,random_state={'seed2':326,'seed3':327}.get(mode,325),max_iter=70,
            early_stopping=False,tol=0,n_iter_no_change=71)
    with threadpool_limits(1):
        model.fit(np.clip(ss.transform(x),-6,6),y)
    out=WORK/'models'
    out.mkdir(exist_ok=True,parents=True)
    path=out/('fold%d%s.npz'%(fold['fold'],'' if mode=='full' else '_'+mode))
    np.savez(path,mu=ss.mean_,sd=ss.scale_,train=fold['train'],loss=model.loss_curve_,
        n=len(x),**{'W'+str(i):w for i,w in enumerate(model.coefs_)},
        **{'b'+str(i):b for i,b in enumerate(model.intercepts_)})
    with np.load(path) as a:
        np.testing.assert_allclose(predict(a,x[:8]),model.predict(np.clip(ss.transform(x[:8]),-6,6)),rtol=1e-6,atol=1e-6)
    return path.name,len(x),model.n_iter_

def scalar_frame(a):
    # Log trace of the gradient structure tensor at each scale, plus two scalar features.
    return np.concatenate([a[...,:1],np.logaddexp(a[...,1:17:4],a[...,2:17:4]),a[...,-2:]],axis=-1)

def predict(model,x):
    z=np.clip((x-model['mu'])/model['sd'],-6,6)
    for k in range(3):
        z=z@model['W%d'%k]+model['b%d'%k]
        if k<2:z=np.tanh(z)
    return z

if __name__=='__main__':
    import sys
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','4')))as pool:
        if sys.argv[1]=='build':
            for v in pool.map(build,VOLS):print(v,flush=True)
        elif sys.argv[1]=='fit':
            from lock import verify
            verify()
            jobs=[pool.submit(fit,f,mode) for mode in ['full','augmented','scalar','seed2','seed3'] for f in FOLDS]
            jobs.extend(pool.submit(fit,f) for f in DATESPLIT)
            for j in jobs:print(j.result(),flush=True)

