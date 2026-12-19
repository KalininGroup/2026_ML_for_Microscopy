"""Exhaustive marginal effects of retaining measured peak neighborhoods."""
from pathlib import Path
import numpy as np
import itertools, json, math, argparse
NAMES=('pinned','jump','side')
ARMS=('primary','displaced','raw','strict')
def allocate(f):
    phi=np.zeros(3)
    for order in itertools.permutations(range(3)):
        before=0
        for i in order:
            after=before+(1<<i)
            phi[i]+=f[after]-f[before]
            before=after
    phi/=6.
    check=np.zeros(3)
    for i in range(3):
        for s in range(8):
            if (s>>i)&1:continue
            check[i]+=(f[s+(1<<i)]-f[s])/(3*math.comb(2,s.bit_count()))
    assert np.max(abs(check-phi))<1e-12
    assert abs(phi.sum()+f[0]-f[-1])<1e-12
    return dict(background=float(f[0]),full=float(f[-1]),adds=phi.tolist(),
                removed=[float(f[-1]-f[7-(1<<i)]) for i in range(3)],margins=f.tolist())
def explain(record,labels):
    assert record.shape==(86,8)
    best=record.argmin(0)
    assert np.all(np.isfinite(record)) and np.min(record)>-1.e-10
    for s in range(8):
        for k in range(3):
            assert np.min(record[:,s|(1<<k)]-record[:,s]) > -1.e-8
    stats={}
    for i,n in enumerate(('angle','dielectric','ratio')):
        same=labels[:,i]==labels[best[-1],i]
        margin=record[~same,:].min(0)-record[same,:].min(0)
        assert margin[-1]>=0
        stats[n]=allocate(margin)
    return dict(winner=labels[best[-1]].tolist(),without=[labels[best[7-(1<<k)]].tolist() for k in range(3)],
                background=labels[best[0]].tolist(),all_winners=labels[best].tolist(),preference=stats)
def summarize(out,verify):
    answer={'order':NAMES,'interpretation':'adds relative to always retained background','arms':{}}
    def unpack(z):return json.loads(z['meta'].item())
    for arm in ARMS:
        views={};fit=[];info=[]
        for i in range(4):
            with np.load(out/f'{arm}{i}.npz',allow_pickle=False) as z:
                m=unpack(z)
                assert m['condition']==arm and m['check']<5e-8
                if i:assert np.array_equal(labels,z['labels'])
                labels=z['labels'];q=z['loss']
                fit.append(q)
                info.append(m)
                views[m['panel']]=dict(**explain(q,labels),counts=m['counts'],total=m['total'])
        for j,k in enumerate(['Wong','Oh']):
            idx=slice(j*2,j*2+2)
            v=explain(np.mean(fit[idx],axis=0),labels)
            coverage=np.mean([np.array(m['counts'])/m['total'] for m in info[idx]],axis=0)
            views[k]=dict(**v,fractions=coverage.tolist())
            p=v['preference']['angle']
            print(arm,k,v['winner'],'angle',np.round([p['background'],*p['adds'],p['full']],5),'omit', [r[0] for r in v['without']])
        answer['arms'][arm]=views
    for k,d in answer['arms']['primary'].items():
        if 'counts' in d:assert d['counts']==answer['arms']['displaced'][k]['counts']
    ans=json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+'\n'
    path=out/'summary.json'
    if verify:assert json.loads(path.read_text())==json.loads(ans)
    else:path.write_text(ans)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    summarize(a.out,a.verify)
