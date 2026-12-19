"""Offline reconstruction of the counterfactual reflection under paired held-out columns."""
from pathlib import Path
import numpy as np
import json,argparse

def one(path,mode):
    with np.load(path,allow_pickle=False) as t:
        L=t['loss'];M=t['folds'];v=t['nominal']
        assert L.shape==(6,5,len(v))
        assert np.isfinite(L).all()
        assert L.min()>-1e-10 and L.max()<=1.+1e-10
        folds=(3,4) if mode=='signed' else (1,2)
        d={}
        for train,test in zip(folds,folds[::-1]):
            testmask=M[test]>0
            assert np.all((M[train]==0)|~testmask)
            if mode=='interior':testmask &= ~t['clipped'][:,train].any(axis=0)
            elif mode=='negative':testmask &= v<0
            elif mode=='positive':testmask &= v>0
            d[str(train)]=dict(total=int(M[test].sum()),used=int(testmask.sum()),
                clipped=t['clipped'][:,train,testmask].sum(axis=1).tolist(),
                loss=L[:,train,testmask].mean(axis=1).tolist() if testmask.any() else None)
        good=[z['loss'] for z in d.values() if z['loss'] is not None]
        return dict(folds=d,loss=np.mean(good,axis=0).tolist() if good else None)

def analyze(f,measurements,tag,mode):
    row={};groups={}
    for j,k in enumerate(measurements[tag]['rows']):
        key=k['scan']
        record=row[key]=one(f/(tag+str(j)+'.npz'),mode)
        if record['loss'] is not None:groups.setdefault(key.split('/')[0],[]).append(record['loss'])
    labs={k:np.mean(x,axis=0).tolist() for k,x in groups.items()}
    y=np.array(list(labs.values()))
    gain=y[:,4:]-y[:,3,None]
    return dict(scans=row,device=labs,mean=y.mean(axis=0).tolist(),gain=gain.mean(axis=0).tolist(),
        wins=(gain>0.).sum(axis=0).tolist(),criterion=bool(len(labs)==3 and (gain>0.).all() and (gain.mean(axis=0)>=.01).all()))

def injection(f,info):
    vals=[]
    for j in range(len(info)):
        with np.load(f/('control%d.npz'%j),allow_pickle=False) as t:vals.append(t['loss'])
    # scan, reference, calibration, noise, injected, fitted and fold
    A=np.stack(vals).mean(-1)
    assert A.shape==(5,2,2,2,3,3) and np.isfinite(A).all()
    out={}
    for i,ref in enumerate(('unstrained','relaxed')):
        record=out[ref]={}
        for q,noise in enumerate(('clean','noise')):
            loss=A[:,i,:,q].reshape(-1,3,3)
            best=loss<=loss.min(axis=-1,keepdims=True)+1e-8
            match=best.diagonal(axis1=1,axis2=2)
            unique=best.sum(-1)==1
            right=match&unique
            record[noise]=dict(n=right.size,exact=int(right.sum()),ties=int((~unique).sum()),
                unique_wrong=int((unique & ~match).sum()),includes_truth=int(match.sum()),
                matrix=(best&unique[:,:,None]).sum(0).tolist(),max_true=float(loss.diagonal(axis1=1,axis2=2).max()))
    return out

def summarize(folder,verify):
    get=lambda f:json.loads((folder/f).read_text())
    m=get('measurements.json')
    result={k:analyze(folder,m,k,'all') for k in ('main','fixed','dense','coarse')}
    for k in ('signed','positive','negative','interior'):result[k]=analyze(folder,m,'main',k)
    result['order']=np.load(folder/'main0.npz',allow_pickle=False)['names'].tolist()
    result['passed']=bool(result['main']['criterion'] and all(min(result[k]['gain'])>0 for k in ('dense','coarse')))
    result['controls']=injection(folder,get('controls.json'))
    result['check']=max(r['cpu_error'] for r in get('controls.json')+sum([d['rows'] for d in m.values()],[]))
    path=folder/'summary.json'
    if verify:assert get('summary.json')==result
    else:
        text=json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n'
        if path.exists():assert path.read_text()==text
        else:path.write_text(text)
    for k in ('main','fixed','signed','interior','dense','coarse','negative','positive'):
        print(k,np.round(result[k]['mean'],5),np.round(result[k]['gain'],5),result[k]['wins'])
    print('Reflection criterion met',result['passed'],'max CPU check',result['check'])
    print('controls',result['controls'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    summarize(a.folder,a.verify)
