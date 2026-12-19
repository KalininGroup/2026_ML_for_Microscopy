"""ChromaGuard v0.8: learned, bounded photometric residual calibration.
Run from ChromaGuard-Qatar. No submission packaging or changes to v0.3.
Uses public original/augmented pairs; group-held-out reconstruction is diagnostic,
not independent validation of the final fitted filter. Official scorer is unchanged.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse, hashlib, json, sys, zipfile, time
from pathlib import Path
import numpy as np

ZIP_SHA='70aefce1a2fc5d12fd69fd8c89eadd79ecd6161018c1679ed3fe6b2ee47a757b'
MODEL_SHA='4085fe3296cadd554d02ac83e64985e526f1b6dbaeb55ed62ae9a34638932f43'
TRAIN_SEEDS=(1701,1709)
CV_SEED=1801
NFEAT=8
RIDGE=0.0001
CAP=8/255

def sha(b): return hashlib.sha256(b).hexdigest()

# The exact same generic feature functions are copied into the runtime filter.
FEATURES=r'''
def _v08_ref(image,info):
    h,w=image.shape[:2]; wells=info['wells']; spots=[]
    for row,below in zip('ABC','BCD'):
        for col in range(1,6):
            keys=[r+str(c) for r in (row,below) for c in (col,col+1)]
            if not all(k in wells for k in keys): continue
            x,y=np.mean([wells[k] for k in keys],axis=0).astype(int)
            patch=image[max(0,y-3):min(h,y+4),max(0,x-3):min(w,x+4)]
            if patch.size: spots.append(patch.reshape(-1,3))
    return np.median(np.concatenate(spots),axis=0) if spots else None

def _v08_valid(obs,target):
    return obs is not None and target.shape==(3,) and np.all(np.isfinite(obs)) and np.all((obs>=25)&(obs<250)) and np.all((target>=20)&(target<250))

def _v08_base(x,obs,target,c):
    return np.clip(np.asarray(x,dtype=np.float64)*target[c]/max(obs[c],1),0,255).astype(np.uint8).astype(float)/255

def _v08_design(x,obs,target,c):
    x=np.asarray(x,dtype=float).reshape(-1)
    b=_v08_base(x,obs,target,c); t=target[c]/255
    # Residual is zero at black and near the white reference. No identity,
    # well name, recipe, timestamp or capture metadata is used at inference.
    z=b-t; q=b*z
    g=np.clip(np.log(target/obs)/.2,-3,3)
    a=np.array([1.,g[c],g[(c+1)%3],g[(c+2)%3]])
    f=np.column_stack((q[:,None]*a[None,:],(q*z)[:,None]*a[None,:]))
    f[x>=255]=0 # cannot recover a clipped sensor channel
    return b,f

def _v08_lut(obs,target,coef,strength):
    x=np.arange(256); cols=[]
    for c in range(3):
        b,f=_v08_design(x,obs,target,c)
        y=b+strength*np.clip(f@coef[c],-8/255,8/255)
        # Quantized monotone map; explicitly preserve original saturated endpoint.
        y=np.maximum.accumulate(np.minimum(np.clip(y,0,1),b[-1]))
        cols.append(np.rint(y*255).astype(np.uint8))
    return np.column_stack(cols).reshape(1,256,3)
'''
exec(FEATURES)

RUNTIME=r'''
_v08_original_correct=correct
_V08_COEF=np.asarray(__COEFS__,dtype=float)
_V08_STRENGTH=__STRENGTH__

def correct(image,info):
    original,flags=_v08_original_correct(image,info)
    obs=_v08_ref(image,info); target=np.asarray(info['plastic'],dtype=float)
    if not _v08_valid(obs,target): return original,flags
    return cv2.LUT(image,_v08_lut(obs,target,_V08_COEF,_V08_STRENGTH)),flags
'''

def sample_xy(info,shape,rng):
    h,w=shape[:2]; xs=[]; ys=[]
    for key,xy in info['wells'].items():
        x,y=map(int,xy); r=int(info['radius'][key]); n=24
        ang=rng.uniform(0,2*np.pi,n); rad=np.sqrt(rng.uniform(0,1,n))*max(r-1,0)
        xs.extend(np.clip(np.rint(x+rad*np.cos(ang)).astype(int),0,w-1)); ys.extend(np.clip(np.rint(y+rad*np.sin(ang)).astype(int),0,h-1))
    return np.asarray(ys,dtype=int),np.asarray(xs,dtype=int)

def stats(): return [np.zeros((3,NFEAT,NFEAT)),np.zeros((3,NFEAT)),np.zeros(3,dtype=np.int64)]

def add(st,im,info,ys,xs,target_samples):
    obs=_v08_ref(im,info); target=np.asarray(info['plastic'],float)
    if not _v08_valid(obs,target): return
    samples=im[ys,xs]
    for c in range(3):
        b,f=_v08_design(samples[:,c],obs,target,c); d=target_samples[:,c]-b
        st[0][c]+=f.T@f; st[1][c]+=f.T@d; st[2][c]+=len(d)

def fit(groups):
    A=sum(s[0] for s in groups); B=sum(s[1] for s in groups); N=sum(s[2] for s in groups)
    return np.stack([np.linalg.solve(A[c]+RIDGE*max(int(N[c]),1)*np.eye(NFEAT),B[c]) for c in range(3)])

def train(root,folder):
    from scoring import new_light, info_for
    from PIL import Image
    index=json.loads((root/'data/index.json').read_text(encoding='utf-8'))
    groups={}; validation={}; count=0
    for i,p in enumerate(index['photos']):
        group=p['set']; st=groups.setdefault(group,stats()); vals=validation.setdefault(group,[])
        im=np.asarray(Image.open(root/'data'/p['file']).convert('RGB'))
        info=info_for(p,index['plastic_rgb']); target=np.asarray(info['plastic'],float)
        obs=_v08_ref(im,info)
        if not _v08_valid(obs,target): continue
        ys,xs=sample_xy(info,im.shape,np.random.default_rng([2027,i]))
        if not len(xs): continue
        canonical=np.column_stack([_v08_base(im[ys,xs,c],obs,target,c) for c in range(3)])
        # Identity pairs regularize away gratuitous changes on original photos.
        add(st,im,info,ys,xs,canonical)
        for s in TRAIN_SEEDS:
            aug=new_light(im,np.random.default_rng([s]+[ord(ch) for ch in p['id']]))
            add(st,aug,info,ys,xs,canonical)
        aug=new_light(im,np.random.default_rng([CV_SEED]+[ord(ch) for ch in p['id']]))
        ob=_v08_ref(aug,info)
        if _v08_valid(ob,target):
            vals.append((ob,target,aug[ys,xs].copy(),canonical))
        count+=1
        if (i+1)%50==0 or i+1==len(index['photos']): print('Training photos visited',i+1,'/',len(index['photos']),flush=True)
    if len(groups)<2 or any(not np.all(s[2]>0) for s in groups.values()): raise RuntimeError('Insufficient valid groups')
    diagnostic={}
    for held,vs in validation.items():
        if not vs: raise RuntimeError('No validation samples for '+held)
        coef=fit([v for k,v in groups.items() if k!=held]); ss=np.zeros(3); n=0
        for obs,target,x,y in vs:
            base=np.column_stack([_v08_base(x[:,c],obs,target,c) for c in range(3)])
            ss[0]+=np.sum((base-y)**2)
            for j,strength in enumerate((.5,1.),1):
                lut=_v08_lut(obs,target,coef,strength)[0]; out=np.column_stack([lut[x[:,c],c] for c in range(3)])/255
                ss[j]+=np.sum((out-y)**2)
            n+=y.size
        rmse=(np.sqrt(ss/n)*255).tolist(); diagnostic[held]=dict(samples=n,baseline=rmse[0],half=rmse[1],full=rmse[2]); print('Held out',held,diagnostic[held],flush=True)
    report=dict(train_seeds=TRAIN_SEEDS,cv_seed=CV_SEED,photos_used=count,group_cv=diagnostic,coefficients=fit(list(groups.values())).tolist())
    (folder/'training.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submission',type=Path,default=Path('ChromaGuard_learned_submission.zip'))
    p.add_argument('--upstream',type=Path,default=Path('upstream'))
    p.add_argument('--train-only',action='store_true')
    p.add_argument('--mode',choices=['plain','hard','both'],default='both')
    p.add_argument('--seeds',nargs='+',type=int,default=[1901,1907])
    p.add_argument('--candidates',nargs='+',choices=['baseline','learned_half','learned_full'],default=['baseline','learned_half','learned_full'])
    a=p.parse_args(); root=a.upstream.resolve(); folder=Path('v08_learned_experiments').resolve(); folder.mkdir(exist_ok=True)
    archive=a.submission.read_bytes()
    if sha(archive)!=ZIP_SHA: p.error('Original evaluated ZIP hash mismatch')
    with zipfile.ZipFile(a.submission) as z: src=z.read('filter.py'); model=z.read('detector_v03.npz')
    if sha(model)!=MODEL_SHA: p.error('Original model hash mismatch')
    if not (root/'scoring.py').is_file() or not (root/'data/index.json').is_file(): p.error('Missing official upstream dataset/scoring.py')
    sys.path.insert(0,str(root)); from scoring import score,load_filter
    scorer_hash=sha((root/'scoring.py').read_bytes()); index_hash=sha((root/'data/index.json').read_bytes())
    key=dict(script_sha256=sha(Path(__file__).read_bytes()),scorer_sha256=scorer_hash,index_sha256=index_hash)
    meta=folder/'training_key.json'; tr=folder/'training.json'
    if tr.exists() and meta.exists() and json.loads(meta.read_text())==key: report=json.loads(tr.read_text()); print('Reusing matching training report')
    else: report=train(root,folder); meta.write_text(json.dumps(key),encoding='utf-8')
    if a.train_only: print('Training and group-held-out diagnostic complete:',tr); return
    entries={}
    for name,strength in [('baseline',0.),('learned_half',.5),('learned_full',1.)]:
        d=folder/name; d.mkdir(exist_ok=True)
        code=src if not strength else src+b'\n'+FEATURES.encode()+RUNTIME.replace('__COEFS__',repr(report['coefficients'])).replace('__STRENGTH__',repr(strength)).encode()
        compile(code,str(d/'filter.py'),'exec'); (d/'filter.py').write_bytes(code); (d/'detector_v03.npz').write_bytes(model); entries[name]=(d/'filter.py',sha(code))
    out=folder/'results.json'; rows=json.loads(out.read_text()) if out.exists() else []
    def match(r,k): return r.get('status')=='ok' and all(r.get(a)==b for a,b in k.items())
    jobs=([('plain',0)] if a.mode in ('plain','both') else [])+([('hard',s) for s in a.seeds] if a.mode in ('hard','both') else [])
    for mode,seed in jobs:
        for name in a.candidates:
            path,digest=entries[name]; k=dict(candidate=name,mode=mode,seed=seed,filter_sha256=digest,model_sha256=MODEL_SHA,scorer_sha256=scorer_hash,index_sha256=index_hash)
            if any(match(r,k) for r in rows): print('SKIP',mode,seed,name,flush=True); continue
            print('\n',mode,seed,name,flush=True); start=time.perf_counter(); row=dict(k)
            def progress(n,total):
                if n%50==0 or n==total: print(f' {n}/{total}',flush=True)
            try:
                row.update(score(load_filter(str(path)),str(root/'data'),light=mode=='hard',anomalies=mode=='hard',seed=seed,progress=progress)); row['status']='ok'
                print(f"score={row['score']:.4f} match={row['match']:.4f} stable={row['stable']:.4f} kept={row['kept']:.4f} F1={row['flags_f1']:.4f}",flush=True)
            except Exception as e: row.update(status='failed',error=f'{type(e).__name__}: {e}'); print(row['error'],flush=True)
            row['elapsed_s']=round(time.perf_counter()-start,2); rows.append(row); tmp=out.with_suffix('.tmp'); tmp.write_text(json.dumps(rows,indent=2),encoding='utf-8'); tmp.replace(out)
    print('Results saved:',out); print('No upload archive generated. v0.3 unchanged.')
if __name__=='__main__': main()
