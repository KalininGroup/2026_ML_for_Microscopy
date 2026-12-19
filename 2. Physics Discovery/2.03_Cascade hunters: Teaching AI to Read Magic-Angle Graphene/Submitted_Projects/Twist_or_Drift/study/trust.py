"""Fixed C2 rule across 144 numerical spectra. See TRUST.md before interpretation."""
from pathlib import Path
import numpy as np
import argparse,json
def calls(loss,truth,models):
    theta=np.rint(np.asarray(models)[:,0]*1000).astype(int)
    target=np.rint(np.asarray(truth)*1000).astype(int)
    assert np.isfinite(loss).all()
    pick=theta[np.argmin(loss,-1)]
    wrong=abs(pick-target[:,None])>20
    first=loss.min(-1)
    second=np.where(pick[...,None]==theta,np.inf,loss).min(-1)
    assert (second>=first).all()
    margin=(second-first)/np.maximum(1e-12,first)
    inside=(pick>theta.min())&(pick<theta.max())
    good=margin>=.10
    return wrong,dict(all=np.ones_like(inside),R1=good,interior=inside,R2=inside&good),dict(margin=-margin,loss=first)

def bounds(error,x,n):
    if n==0:return [0,0]
    q=np.sort(x.ravel())[n-1]
    a=int(error[x<q].sum())
    r=int(n-(x<q).sum())
    u=error[x==q]
    return [int(a+max(0,r-(~u).sum())),int(a+min(r,u.sum()))]

def counts(mask,error):
    n=int(mask.sum());b=int((mask&error).sum())
    return dict(n=n,wrong=b,spectra=int(mask.any(1).sum()),rate=b/n if n else None)

def analyze(error,masks,ranks,idx,cols):
    e=error[idx,cols]
    out={k:counts(v[idx,cols],e) for k,v in masks.items()}
    n=out['R2']['n']
    out['matched_errors']={k:bounds(e,v[idx,cols],n) for k,v in ranks.items()}
    if not n:
        out.update(verdict='not estimable',undefined=20000)
        return out
    y=masks['R2'][idx,cols]
    rng=np.random.default_rng(912669)
    k=len(e)//4
    ids=np.column_stack([rng.integers(i,i+12,size=(20000,12)) for i in range(0,k,12)])
    def totals(v):return v.reshape(k,-1).sum(1)[ids].sum(1)
    d=totals(y)
    ok=d>0
    delta=totals(y&e)[ok]/d[ok]-totals(e)[ok]/e.size
    lo,hi=np.quantile(delta,[.025,.975])
    a,b=out['all']['rate'],out['R2']['rate']
    verdict=('not estimable' if n<10 or out['all']['wrong']<5 else
             'supported' if b<=.5*a and hi<0 else 'refuted' if b>=a else 'inconclusive')
    out.update(verdict=verdict,undefined=int((~ok).sum()),difference=b-a,interval=[float(lo),float(hi)])
    return out

def run(root,tiles,verify):
    config=json.loads((root/'design.json').read_text())
    spec=json.loads((tiles/'design.json').read_text())
    target=np.array(config['target'])
    assert target.shape==(144,3) and np.all(np.ptp(target.reshape(36,4,3)[:,:,1:],axis=1)==0)
    assert len(np.unique(target[:,1:],axis=0))==36
    out=dict(bootstrap=20000,seed=912669,margin_cut=.10)
    for mode in ('profiled','known'):
        losses=np.concatenate([np.load(root/q['name'],allow_pickle=False)[mode] for q in config['panels']],axis=1)
        assert losses.shape==(144,17,86)
        e,y,z=calls(losses,target[:,0],config['materials'])
        z['position']=np.broadcast_to(e[:48].mean(0),e.shape)
        d=out[mode]={}
        for name,ix in [('development',slice(0,48)),('A',slice(48,96)),('B',slice(96,144)),('both',slice(48,144))]:
            d[name]={key:analyze(e,y,z,ix,cols) for key,cols in [('survey',slice(0,1)),('tiles',slice(1,17))]}
        x=d['both']['tiles']
        print(mode,x['verdict'],x['all'],x['R2'],x.get('interval'),x['matched_errors'])
        labels=spec['labels']
        losses=np.concatenate([np.load(tiles/('b0_%d.npz'%j),allow_pickle=False)[mode][:,:4] for j in range(4)],1)
        assert losses.shape==(8,16,86)
        e,y,_=calls(losses,[int(i[-3:])/100 if i[-3:].isdigit() else 1.05 for i in labels],spec['material'])
        d['conditional']={label:{r:counts(v[i:i+1],e[i:i+1]) for r,v in y.items()} for i,label in enumerate(labels)}
    f=root/'trust.json'
    if verify: assert json.loads(f.read_text())==out
    else:f.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('catalogues',type=Path)
    p.add_argument('controls',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    run(a.catalogues,a.controls,a.verify)
