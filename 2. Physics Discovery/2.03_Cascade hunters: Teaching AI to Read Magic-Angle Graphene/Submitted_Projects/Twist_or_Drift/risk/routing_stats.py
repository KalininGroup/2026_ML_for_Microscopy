"""Check survey selection of angle scores without any learned parameters."""
import argparse,hashlib,json
import numpy as np
from pathlib import Path
from scipy.special import expit
from unseen_stats import calculate

def evaluate(root,test,verify):
    link=json.loads((root/'links.json').read_text())
    for k,f in [('lock',root/'frozen.json'),('test',root/'selector.npz'),('table',test/'scores.npz')]:
        assert link[k]==hashlib.sha256(f.read_bytes()).hexdigest()
    d=json.loads((test/'design.json').read_text())
    assert d['arms']==['LMF','HF2','HF'] and d['classifiers']==['frozen','mixed','only']
    coords=np.array(d['labels'])
    with np.load(test/'scores.npz',allow_pickle=False)as data:
        source=data['origin'];z=data['score'];h=data['render']
        assert np.all(data['drift'].reshape(-1,4)==np.arange(4))
        for k in ['render','origin','rep']:assert np.all(np.diff(data[k].reshape(-1,4),axis=1)==0)
    with np.load(root/'selector.npz',allow_pickle=False)as f:
        q=f['logit']
        assert q.shape==(len(z)//4,3,4) and np.isfinite(q).all()
        w=np.repeat(expit(q.mean(2)),4,axis=0)
    f=coords[source,1]*100+coords[source,2]
    answer=dict(seed=912695,draws=20000)
    for i,view in enumerate(['native','uniform']):
        ok=h==i
        n=len(np.unique(f[ok]))
        sample=np.random.default_rng(912695).integers(n,size=(20000,n))
        out=answer[view]=dict(surveys=int(ok.sum()//4),pairs=int(ok.sum()*8),families=n)
        p=w[ok]
        out['field_accuracy']=float(((p[:,0]<=.5).mean()+(p[:,1]>.5).mean())/2)
        out['p_hf2']=p.mean(0).tolist()
        out['pick_specialist']=(p>.5).mean(0).tolist()
        for j,k in enumerate(d['arms']):
            a=z[ok,j,1];b=z[ok,j,2]
            assert a.shape==(int(ok.sum()),8,3)
            v=p[:,j,None,None]
            scores=dict(mixed=a,specialist=b,half=.5*(a+b),soft=a*(1-v)+v*b,hard=np.where(v>.5,b,a))
            if k!='HF':scores['oracle']=a if k=='LMF' else b
            out[k]={name:calculate(m,f[ok],0) for name,m in scores.items()}
        worst=out['worst']={};samples={}
        for name in out['LMF']:
            u=np.array([out[k][name]['by_family']for k in ('LMF','HF2')])
            worst[name]=float(u.mean(1).min())
            samples[name]=u[:,sample].mean(2).min(0)
        out['change']=worst['soft']-max(worst['mixed'],worst['specialist'])
        gain=samples['soft']-np.maximum(samples['mixed'],samples['specialist'])
        out['interval']=np.percentile(gain,[2.5,97.5]).tolist()
        for k in ('LMF','HF'):
            b=out[k]
            out['delta_'+k]=b['soft']['auc']-b['mixed']['auc']
        print(view,out['field_accuracy'],worst,out['change'],out['interval'],out['delta_HF'])
    r=answer['native']
    answer['success']=bool(r['field_accuracy']>.75 and r['change']>=.02 and r['interval'][0]>0 and r['delta_LMF']>=-.01)
    answer['unseen_guard']=bool(r['delta_HF']>=-.02)
    path=root/'summary.json'
    if verify: assert json.loads(path.read_text())==answer
    else:path.write_text(json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('test',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    evaluate(a.folder,a.test,a.verify)
