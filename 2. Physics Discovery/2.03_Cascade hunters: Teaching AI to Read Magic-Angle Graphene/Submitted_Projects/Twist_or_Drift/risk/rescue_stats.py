"""Replay all intervention scores and cluster intervals on the compact score archive."""
from pathlib import Path
import numpy as np
import hashlib,json,argparse
from domain_stats import summarize
def measure(out,verify):
    spec=json.loads((out/'design.json').read_text())
    assert hashlib.sha256((out/'locked.json').read_bytes()).hexdigest()==spec['lock']
    with np.load(out/'scores.npz',allow_pickle=False)as f:
        src=f['origin'];m=f['material'];h=f['render'];d=f['drift'];r=f['rep']
        z=f['score'];outside=f['extra']
    assert len(src)==6*4*2*len(spec['source']) and z.shape==(len(src),2,3,8,3) and np.isfinite(z).all()
    assert np.array_equal(np.unique(src),spec['source'])
    assert len(np.unique(((src*6+r)*4+d)*2+h))==len(src)
    bits=(np.arange(8)[:,None]>>np.arange(3)[None,:])&1
    labels=np.array(spec['labels'])
    assert np.all(abs(labels[m]-labels[src][:,None,:])==bits*[2,20,10])
    assert np.all(np.diff(src.reshape(-1,8),axis=1)==0)
    assert np.array_equal(d.reshape(-1,8),np.tile(np.arange(4),(len(src)//8,2)))
    assert np.array_equal(h.reshape(-1,8),np.tile(np.repeat([0,1],4),(len(src)//8,1)))
    clean=(outside.reshape(-1,2,4,2,8).max((1,3,4))==0)
    keep=np.repeat(clean[:,None,:],2,axis=1).reshape(-1)
    groups=labels[src,1]*100+labels[src,2]
    answer=dict(eligible=len(spec['eligible']),sources=len(spec['source']),n=len(src)*8,seed=912622,draws=20000)
    for section,mask in [('all',np.ones_like(keep)),('supported',keep)]:
        T=answer[section]={}
        for j,geometry in enumerate(('native','uniform')):
            use=mask&(h==j)
            keys=np.unique(groups[use])
            chosen=np.random.default_rng(912622).integers(len(keys),size=(20000,len(keys)))
            block=T[geometry]=dict(families=keys.tolist(),pairs=int(use.sum()*8))
            for ik,regime in enumerate(spec['arms']):
                table=block[regime]={}
                for c,k in enumerate(spec['classifiers']):
                    table[k]=summarize(z[use,ik,c],groups[use],{'safer':0.})
                    for row in table[k]['by_background'].values():row['zero_cut']=row.pop('safer')
                    table[k].pop('safer')
                for t,u in (('mixed','frozen'),('only','frozen'),('mixed','only')):
                    delta=np.array(table[t]['by_family'])-table[u]['by_family']
                    lo,hi=np.percentile(delta[chosen].mean(1),[1.25,98.75])
                    table[t+'_minus_'+u]=dict(estimate=float(delta.mean()),low=float(lo),high=float(hi))
                print(section,geometry,regime,[round(table[k]['auc'],5)for k in spec['classifiers']])
    p=answer['all']['native']
    win=p['HF2']['mixed_minus_frozen']
    answer['success']=bool(len(p['families'])>=8 and win['low']>0 and win['estimate']>=.15 and
       p['HF2']['mixed']['auc']>=.85 and p['LMF']['mixed_minus_frozen']['estimate']>=-.05)
    dest=out/'summary.json'
    if verify:assert json.loads(dest.read_text())==answer
    else:dest.write_text(json.dumps(answer,indent=2,allow_nan=False,sort_keys=True)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    measure(a.folder,a.verify)
