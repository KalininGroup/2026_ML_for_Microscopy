"""Replay solver transfer without any spectra or neural-network weights."""
import numpy as np
from pathlib import Path
import hashlib, json, argparse
from stats import auc,BG

def summarize(score,groups,cuts):
    metrics=[];rows={}
    for b,name in enumerate(BG):
        subset=score[:,2*b:2*b+2,0]
        results=[]
        for g in np.unique(groups):
            s=subset[groups==g].ravel()
            y=(np.arange(len(s))%2)==1
            single={}
            for key,cut in cuts.items():
                single[key]=[(s[~y]>cut).mean(),(s[y]>cut).mean()]
            results.append([auc(y,s)]+[v for k in cuts for v in single[k]])
        est=np.array(results)
        tab={'auc':float(est[:,0].mean()),'family':est[:,0].tolist()}
        for i,k in enumerate(cuts):
            tab[k]=dict(fpr=float(est[:,1+2*i].mean()),tpr=float(est[:,2+2*i].mean()))
        rows[name]=tab
        metrics.append(est[:,0])
    x=np.mean(metrics[1:],axis=0)
    bits=(np.arange(8)[:,None]>>np.arange(3)[None,:])&1
    success=all(rows[k]['safer']['fpr']<=.05 and rows[k]['safer']['tpr']>=.70 for k in BG[1:])
    return dict(by_background=rows,auc=float(x.mean()),by_family=x.tolist(),safer=success,
                flags=((score>0)==bits).mean((0,1)).tolist())

def analyze(dst,lock,verify):
    p=json.loads((dst/'design.json').read_text())
    assert p['lock']==hashlib.sha256(lock.read_bytes()).hexdigest()
    cuts=json.loads(lock.read_text())['cuts']
    with np.load(dst/'scores.npz',allow_pickle=False) as t:
        k=t['origin']
        y=t['material']
        assert len(k)==len(p['source'])*6*4*2
        assert np.array_equal(np.unique(k),p['source'])
        assert len(np.unique(((k*6+t['rep'])*4+t['drift'])*2+t['render']))==len(k)
        label=np.array(p['labels'])
        bits=(np.arange(8)[:,None]>>np.arange(3)[None,:])&1
        assert np.all(abs(label[y]-label[k][:,None,:])==bits*np.array([2,20,10]))
        scores=t['score'];m=t['extra'];render=t['render']
        assert np.all(np.isfinite(scores)) and scores.shape==(len(k),3,8,3)
        assert np.all(np.diff(k.reshape(-1,8),axis=1)==0)
        assert np.array_equal(t['drift'].reshape(-1,8),np.tile(np.arange(4),(len(k)//8,2)))
        assert np.array_equal(render.reshape(-1,8),np.tile(np.repeat([0,1],4),(len(k)//8,1)))
    clean=(m.reshape(-1,2,4,3,8).max((1,3,4))==0)
    eligible=np.repeat(clean[:,None,:],2,axis=1).reshape(-1)
    groups=label[k,1]*100+label[k,2]
    answer=dict(repetitions=6,seed=912449,draws=20000,sources=len(p['source']),n=len(k)*8,clean=int(clean.sum()))
    for u,keep in [('all',np.ones_like(eligible)),('supported',eligible)]:
        out={}
        for i,name in enumerate(['native','uniform']):
            subset=keep&(render==i)
            g=groups[subset]
            unique=np.unique(g)
            table={}
            samples=np.random.default_rng(912449).integers(len(unique),size=(20000,len(unique)))
            for j,tag in enumerate(p['arms']):
                r=summarize(scores[subset,j],g,cuts)
                if j:
                    change=np.array(r['by_family'])-np.array(table['LMF']['by_family'])
                    bounds=np.quantile(change[samples].mean(1),[.0125,.9875])
                    r['change']=dict(gain=float(np.mean(change)),interval=bounds.tolist(),
                              passes=bool(len(unique)>=8 and r['auc']>=.90 and np.mean(change)>=-.05))
                table[tag]=r
            out[name]=dict(material_families=unique.tolist(),pairs=int(len(g)*8),estimates=table)
            print(u,name,[round(v['auc'],5) for v in table.values()])
        answer[u]=out
    answer['success']=all(v.get('change',{'passes':True})['passes'] for v in answer['all']['native']['estimates'].values())
    path=dst/'summary.json'
    if verify:assert json.loads(path.read_text())==answer
    else:path.write_text(json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('lock',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    analyze(a.folder,a.lock,a.verify)
