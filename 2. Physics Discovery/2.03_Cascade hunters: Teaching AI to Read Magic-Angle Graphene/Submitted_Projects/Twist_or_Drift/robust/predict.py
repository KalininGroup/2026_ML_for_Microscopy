"""Fit scans without reading evaluation targets. The evaluator joins predictions to arm labels by row."""
from pathlib import Path
import numpy as np
import sys, argparse, json, time, os, hashlib
from worlds import (geometry, ACTUAL, digest, Library, TRAIN_N, save,
                    PANELS, load_panel, select)
from chreal.realfit import CONFIG, blocks, bootstrap, make_search
from chreal.engine import fit_maps_multi
from cascade_hunters.baseline import Baseline, DV

SEEDS=[730801,730802,730803,730804]


def observations(root,stage,fov):
    counts={'dev':2, 'test':4, 'physics':4, 'reference':2}
    files=[]
    for i in range(counts[stage]):
        p=root/stage/('fov%d'%fov)/('r%03d.npy'%i)
        files.append(p)
    return files


def write_array(filename,**payload):
    with filename.with_suffix('.partial').open('wb') as f:
        np.savez_compressed(f,**payload)
    filename.with_suffix('.partial').replace(filename)


def record(out, file, model, input_sha, method, **kw):
    d=dict(input_sha=input_sha,model=model,method=method)
    for k,Y in kw.items():
        assert np.isfinite(Y).all(),k
        d[k]=Y
    write_array(out/(file.stem+'_'+model+'.npz'),**d)


def pca(a):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    def transform(A):
        z=A-A.mean(1,keepdims=True)
        return (z/(z.std(1,keepdims=True)+1.e-9)).reshape(len(A),-1)
    X=None;hashes=[]
    for i in range(TRAIN_N):
        src=a.root/'train'/('fov%d'%a.fov)/('r%03d'%i)
        meta=json.loads(src.with_suffix('.json').read_text())
        data=src.with_suffix('.npy')
        assert meta['sha256']==digest(data.read_bytes())
        assert [j[0] for j in meta['jobs'] if j[1]=='plain']==list(range(86))
        hashes.append(meta['sha256'])
        plain=np.load(data,allow_pickle=False)[[j[1]=='plain' for j in meta['jobs']]]
        U=transform(plain)
        if X is None:
            X=np.empty((TRAIN_N*86,U.shape[1]),np.float32)
        X[i*86:(i+1)*86]=U
    Y=np.tile(np.arange(86),TRAIN_N)
    pp=PCA(n_components=200,svd_solver='randomized',random_state=0).fit(X)
    Z=pp.transform(X)
    sc=StandardScaler().fit(Z)
    clf=LogisticRegression(C=1.,max_iter=500).fit(sc.transform(Z),Y)
    assert np.array_equal(clf.classes_,np.arange(86))
    print('PCA training',a.fov,len(Y),clf.score(sc.transform(Z),Y),flush=True)
    tag=digest(''.join(hashes).encode())
    def evaluate(X):
        return clf.decision_function(sc.transform(pp.transform(transform(X))))
    return evaluate,tag


def neural(a):
    from training import restore, get_device, normalize, torch
    device=get_device(a.device)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    restored=[]
    hashes=[]
    for seed in SEEDS:
        path=a.models/('fov%d_%s_%d'%(a.fov,a.method,seed))
        info=json.loads(path.with_suffix('.json').read_text())
        assert info['n_train']==86*TRAIN_N and info['fov']==a.fov and info['arm']==a.method and info['seed']==seed
        hashes.append(info['model_sha256'])
        restored.append(restore(path,device,info))
    @torch.inference_mode()
    def predict(X):
        blocks=[]
        for i in range(0,len(X),96):
            A=normalize(torch.from_numpy(X[i:i+96].copy()).to(device))
            blocks.append(torch.stack([n(A) for n in restored],dim=0).cpu().numpy())
        return np.concatenate(blocks,axis=1)
    return predict,digest(''.join(hashes).encode())


def physical(a,out,files):
    lib=Library()
    p=load_panel(*PANELS[a.fov])
    bias,gate,_,nu=select(p)
    S=make_search(p,bias,gate)
    weight=np.ones((1,len(gate)))
    lab=blocks(nu,CONFIG['block_nu'])
    with np.errstate(over='ignore'):
        ref=Baseline(bias=bias)
    devices=None if a.devices=='cpu' else list(map(int,a.devices.split(',')))
    batch=a.batch if a.batch else 4000//len(gate)
    dtype=np.float64 if a.double else np.float32
    start=time.perf_counter()
    for file in files:
        token=digest(file.read_bytes())
        X=np.load(file,mmap_mode='r',allow_pickle=False)
        if a.limit:
            X=X[:a.limit]
        size=len(X)
        records=[]
        for lo in range(0,size,batch):
            x=np.asarray(X[lo:lo+batch],float)
            d=digest(x.tobytes())
            loc=out/(file.stem+'_batch%04d.npz'%lo)
            if loc.exists():
                with np.load(loc,allow_pickle=False) as dat:
                    assert str(dat['sha'])==d and str(dat['precision'])==np.dtype(dtype).name
                    records.append({k:dat[k] for k in ('freq','loss','base')})
                continue
            result=fit_maps_multi(lib,S,x,weight,devices=devices,dtype=dtype,topk=8)
            loss=result['tk_tot'][:,0,:,0].T.copy()
            freq=[];nominal=[]
            for b in range(len(x)):
                h,_=bootstrap(result['tk_col'][:,0,b],lab,300,7)
                forecast=ref.predict(x[b],nu*DV)
                nominal.append([forecast[k] for k in ('theta','eps','w0w1')])
                freq.append(h)
            block=dict(freq=np.asarray(freq),base=np.asarray(nominal),loss=loss)
            assert all(np.isfinite(v).all() for v in block.values())
            assert np.allclose(block['freq'].sum(1),1)
            write_array(loc,sha=d,precision=np.dtype(dtype).name,**block)
            records.append(block)
            print(file.stem,lo+len(x),'of',size,'maps',round(time.perf_counter()-start,1),flush=True)
        aggregate={k:np.concatenate([r[k] for r in records]) for k in records[0]}
        record(out,file,'physical',token,'bootstrap 300 seed 7 '+np.dtype(dtype).name,**aggregate)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--models',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--method',choices=ACTUAL+['pca','physical'],required=True)
    p.add_argument('--stage',choices=['dev','test','physics','reference'],required=True)
    p.add_argument('--fov',type=int,required=True,choices=[0,3])
    p.add_argument('--device',default='0')
    p.add_argument('--devices',default='0,1,2,3')
    p.add_argument('--batch',type=int)
    p.add_argument('--limit',type=int)
    p.add_argument('--double',action='store_true')
    a=p.parse_args()
    files=observations(a.root,a.stage,a.fov)
    out=a.out/a.stage/('fov%d'%a.fov)
    out.mkdir(exist_ok=True,parents=True)
    if a.limit:
        assert a.stage=='dev' and 'pilot' in str(a.out)
        files=files[:1]
    if a.method=='physical':
        physical(a,out,files)
        return
    predict,method=pca(a) if a.method=='pca' else neural(a)
    for file in files:
        token=digest(file.read_bytes())
        X=np.load(file,allow_pickle=False)
        logits=predict(X)
        assert logits.shape[-2:]==(len(X),86)
        record(out,file,a.method,token,method,logits=logits)
        print(a.method,file.stem,logits.shape,flush=True)


if __name__=='__main__':
    main()
