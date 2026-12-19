"""Fit on development observations only. Apply frozen rules without reading test labels."""
from pathlib import Path
import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize
import argparse, json
from worlds import save,Library,digest,ACTUAL
from predict import observations,write_array

RULES={'pca':['pca'],'plain':['plain'],'randomized':['randomized'],
       'hybrid':['randomized','frequency','profile'],'pca_hybrid':['pca','frequency','profile']}


def read(root,pred,stage,fov):
    bundle={}
    inputs=[]
    fingerprints={}
    for file in observations(root,stage,fov):
        inputs.append(digest(file.read_bytes()))
        for model in ACTUAL+['pca','physical']:
            fp=pred/stage/('fov%d'%fov)/(file.stem+'_'+model+'.npz')
            with np.load(fp,allow_pickle=False) as rec:
                assert str(rec['input_sha'])==inputs[-1] and str(rec['model'])==model
                assert str(rec['method'])==fingerprints.setdefault(model,str(rec['method']))
                if model=='physical':
                    for key in ('freq','loss','base'):
                        bundle.setdefault(key,[]).append(rec[key])
                else:
                    logits=rec['logits'].astype(float)
                    if model in ACTUAL:
                        assert logits.ndim==3 and len(logits)==4
                        logits=logits.mean(0)
                    assert logits.shape[1]==86
                    bundle.setdefault(model,[]).append(logits)
    d={k:np.concatenate(v).astype(float) for k,v in bundle.items()}
    assert len({len(v) for v in d.values()})==1
    assert np.min(d['loss'])>=-1.e-5 and np.min(d['freq'])>=0.
    np.testing.assert_allclose(d['freq'].sum(1),1)
    d['frequency']=np.log(d['freq']+1./300.)
    d['profile']=-np.log(d['loss']+.01)
    return d,fingerprints,inputs


def design(d,keys):
    X=np.stack([d[key] for key in keys],axis=-1)
    return X-X.max(1,keepdims=True)


def fit(X,y,penalty):
    def objective(w):
        logits=X@w
        z=logsumexp(logits,axis=1)
        nll=np.mean(z-logits[np.arange(len(y)),y])
        err=np.exp(logits-z[:,None])
        err[np.arange(len(y)),y]-=1.
        grad=np.einsum('bc,bcd->d',err,X)/len(y)
        return nll+penalty*w@w,grad+2.*penalty*w
    n=X.shape[-1]
    result=minimize(objective,np.ones(n),jac=True,method='L-BFGS-B',
        bounds=([(0.,None)]*n if n>1 else [(1.e-5,100.)]),
        options=dict(ftol=1.e-13,gtol=1.e-9,maxiter=300))
    assert result.success, result.message
    return dict(weights=result.x.tolist(),objective=float(result.fun),penalty=penalty)


def train(a):
    d,fingerprints,inputs=read(a.root,a.pred,'dev',a.fov)
    targets=[]
    for f in observations(a.root,'dev',a.fov):
        meta=json.loads(f.with_suffix('.json').read_text())
        assert meta['sha256']==digest(f.read_bytes()) and meta['stage']=='dev'
        targets.extend(k for k,_,_ in meta['jobs'])
    y=np.asarray(targets)
    assert len(y)==2064 and np.all(np.bincount(y)==24)
    scores={}
    for name,keys in RULES.items():
        X=design(d,keys)
        scores[name]=dict(keys=keys,**fit(X,y,.001 if len(keys)>1 else 0.))
    return dict(fov=a.fov,dev_sha256=inputs,models=fingerprints,methods=scores)


def apply(d,rules,labels):
    ans=dict(nominal=d['base'],physics=d['freq']@labels,physics_mode=labels[d['freq'].argmax(1)],
                minimum_loss=labels[d['loss'].argmin(1)])
    for name,rule in rules['methods'].items():
        logits=design(d,rule['keys'])@np.asarray(rule['weights'])
        P=softmax(logits,axis=1)
        np.testing.assert_allclose(P.sum(1),1)
        ans[name]=P@labels
        ans[name+'_mode']=labels[logits.argmax(1)]
        ans[name+'_confidence']=P.max(1)
    return ans


def main():
    p=argparse.ArgumentParser()
    for k in ('root','pred','out'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--stage',choices=['dev','test','physics','reference'],required=True)
    p.add_argument('--fov',type=int,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    lock=a.out/('frozen_fov%d.json'%a.fov)
    if a.stage=='dev':
        rules=train(a)
        if lock.exists():
            assert json.loads(lock.read_text())==rules
        else:
            save(lock,rules)
        print('development',a.fov,{k:np.round(d['weights'],4).tolist() for k,d in rules['methods'].items()})
    else:
        rules=json.loads(lock.read_text())
    d,fingerprints,inputs=read(a.root,a.pred,a.stage,a.fov)
    assert rules['models']==fingerprints and a.fov==rules['fov']
    result=apply(d,rules,Library().labels())
    output=a.out/('%s_fov%d.npz'%(a.stage,a.fov))
    write_array(output,sha256=inputs,lock=digest(lock.read_bytes()),**result)
    print(a.stage,a.fov,len(d['freq']),'forecasts',flush=True)


if __name__=='__main__':
    main()
