"""Independent paired comparisons without an ROC library, plus a cross-device check."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def load(path):
    with np.load(path,allow_pickle=False) as t:return dict(t.items())
def pair_count(x):
    # Directly enumerate every positive-negative pair, giving a tie half weight.
    assert x.ndim==2 and x.shape[1]==8
    stats=[]
    for j in (2,4,6):
        a,b=x[:,j+1,None],x[None,:,j]
        stats.append(float(((a>b).sum()+.5*(a==b).sum())/(len(x)**2)))
    return np.mean(stats)
def review(original,repeated,output,verify):
    meta=json.loads((original/'design.json').read_text())
    reference=json.loads((original/'summary.json').read_text())
    assert meta['seed']==912800 and meta['arms']==['LMF','HF2','HF']
    left=load(original/'scores.npz')
    right=load(repeated)
    assert set(left)==set(right)
    delta={}
    for k in left:
        if k not in ('score','logit'):assert np.array_equal(left[k],right[k]),k
        else:delta[k]=float(np.max(abs(left[k]-right[k])))
    family=np.asarray(meta['labels'])[left['origin'],1:]@[100,1]
    groups=np.unique(family)
    assert len(groups)==12
    n=left['score'].shape[0]*3*8
    assert n==50688
    answer=dict(pairs=n,max_difference=delta)
    choices=[]
    for tag,v in [('first',left),('repeat',right)]:
        z=v['logit'].sum(2)*.25
        w=1/(1+np.exp(z[:,:,0]-z[:,:,1])+np.exp(z[:,:,2]-z[:,:,1]))
        s=v['score']
        combined=s[:,:,3]+w[...,None]*(s[:,:,2]-s[:,:,3])
        choices.append(combined)
        out=answer[tag]={}
        for k,r in enumerate(['native','uniform']):
            res=out[r]={}
            for bank,score in [('chosen',combined),('pooled4',s.sum(axis=2)*.25)]:
                values=[]
                for j,field in enumerate(meta['arms']):
                    est=np.asarray([pair_count(score[(family==g)&(v['render']==k),j])for g in groups])
                    if tag=='first':
                        expect=reference['all'][r][bank][field]['by_family']
                        np.testing.assert_allclose(est,expect,rtol=0,atol=2e-15)
                    values.append(float(est.mean()))
                res[bank]=values
            res['min_difference']=min(res['chosen'])-min(res['pooled4'])
    answer['different_zero_decisions']=int(((choices[0]>0)!=(choices[1]>0)).sum())
    answer['largest_choice_difference']=float(np.abs(choices[0]-choices[1]).max())
    answer['files']=[hashlib.sha256(f.read_bytes()).hexdigest()for f in (original/'scores.npz',repeated)]
    if verify: assert answer==json.loads(output.read_text())
    else: output.write_text(json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(n,answer['different_zero_decisions'],delta,answer['repeat']['native']['min_difference'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('original','repeat','output'):p.add_argument(k,type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    review(a.original,a.repeat,a.output,a.verify)
