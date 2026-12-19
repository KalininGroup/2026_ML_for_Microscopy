"""Independent exact-weight recount of 405,504 classifications per decision rule."""
import json,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
def read(name):return json.loads((root/name).read_text())
def main():
    report=read('results/limit/summary.json')
    rules={k:read(k) for k in ['limit/policy.json','results/noise/locked.json']}
    new,prior=rules.values()
    for line in (root/'limit/received.utc').read_text().splitlines()[1:]:
        digest,base=line.split()
        assert digest==hashlib.sha256((root/'limit'/base).read_bytes()).hexdigest()
    data=root/'results/limit'
    results={k:[] for k in ['primary','previous','single','zero']}
    n=0
    for noise in ['normal','high']:
        d=json.loads((data/noise/'design.json').read_text())
        assert d['seed']==912830
        with np.load(data/noise/'scores.npz',allow_pickle=False) as pack:
            M=np.array(d['labels'])
            src=M[pack['origin']]
            delta=abs(M[pack['material']]-src[:,None,:])
            code=delta@np.array([.5,.1,.4])
            assert np.array_equal(np.sort(code),np.broadcast_to(np.arange(8),code.shape))
            assert np.isin(delta[...,0],[0,2]).all() and np.isin(delta[...,1],[0,20]).all() and np.isin(delta[...,2],[0,10]).all()
            pos=np.argsort(code)
            labels=np.unique(src[:,1:],axis=0)
            assert len(labels)==12
            sel=pack['render']
            p=pack['logit']
            odds=np.exp(np.mean(p[:,:,:,0]-p[:,:,:,1],axis=2))+np.exp(np.mean(p[:,:,:,2]-p[:,:,:,1],axis=2))
            y=(pack['score'][:,:,2]+odds[:,:,None]*pack['score'][:,:,3])/(1+odds[:,:,None])
            if noise=='normal':
                obs=[pack[k]for k in ('origin','drift','material','logit','rep','render')]
            else:
                assert all(np.array_equal(a,pack[k])for a,k in zip(obs,('origin','drift','material','logit','rep','render')))
        n+=int(y.size)
        for i,grid in enumerate(['native','uniform']):
            mask=sel==i
            weights=np.zeros(len(y),dtype=np.int64)
            for family in labels:
                m=mask & np.all(src[:,1:]==family,axis=1)
                assert m.sum() in [192,384]
                weights[m]=384//m.sum()
            assert weights.sum()==4608
            for field in range(3):
                score=np.take_along_axis(y[:,field],pos,1)
                for name,cut in [('primary',new),('previous',prior),('single',2.30),('zero',0.)]:
                    val=np.where(odds[:,field]<=1.,cut['hf2'],cut['rest'])[:,None] if isinstance(cut,dict) else cut
                    counts=weights@(score>val)
                    actual=counts.reshape(4,2)/4608
                    expected=report[grid][name][noise]['mean'][field]
                    np.testing.assert_allclose(actual,expected,rtol=0,atol=5.e-16)
                    results[name].extend(counts.reshape(4,2))
    assert n==405504
    for name,rows in results.items():
        fp,tp=np.array(rows).T
        assert len(fp)==48
        passes=int(np.sum((20*fp<4608)&(2*tp>=4608)))
        assert passes==sum(report[k][name]['passed']for k in ('native','uniform'))
        print(name,passes,'of 48, maximum FP / minimum TP',fp.max(),tp.min(),'per 4608 weighted units')
    assert report['success'] and report['uniform_guard']
    print(n,'pairs. All 384 decision rates agree.')
if __name__=='__main__':main()
