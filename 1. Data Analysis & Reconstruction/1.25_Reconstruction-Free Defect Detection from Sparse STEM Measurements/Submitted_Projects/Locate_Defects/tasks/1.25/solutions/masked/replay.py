"""Recompute all scores on mini without torch from raw coordinates."""
from pathlib import Path
import numpy as np,sys,json,hashlib
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
base=Path(__file__).resolve().parent
src=Path(sys.argv[1])
lock=json.loads((base/'lock.json').read_text())
for name,digest in lock['files'].items():
    path=(src if name=='images.sha256' else base)/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
for key in ('recon','aware'):
    path=base/f"{key}-{lock[key]['step']}.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==lock[key]['sha']
for line in (base/'bbox.sha256').read_text().splitlines():
    digest,name=line.split()
    assert hashlib.sha256((src/name).read_bytes()).hexdigest()==digest
pred=np.load(base/'predictions.npz')
cases=json.loads((base/'cases.json').read_text())
summary=json.loads((base/'summary.json').read_text())
methods=('classical','recon','aware')
rates=(10,25,50)
assert len(cases)==len(pred.files)==540
rows={(c['id'],c['seed'],c['rate'],c['method']):c for c in cases}
points={}
examples=[]
for i in range(88,108):
    t=np.loadtxt(src/f'bbox/{i}.txt')[:,1:3]*1024
    for s in (1,2,3):
        q=points[f'{i}_{s}']=dict(truth=t.tolist())
        ranks=np.random.default_rng([20261216,s,i]).permutation(1024**2)
        for rate in rates:
            mask=ranks<round(1024**2*rate/100)
            digest=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
            for method in methods:
                row=rows[i,s,rate,method]
                assert row['mask_sha']==digest and row['observed']==mask.sum()
                p=pred[f'{method}_{i}_{s}_{rate}']
                assert np.isfinite(p).all() and (p[:,2]>=lock[method]['thresholds'][str(rate)]).all()
                d=cdist(t,p[:,:2])
                a,b=linear_sum_assignment(np.where(d<=4,d,1e6))
                hit=d[a,b]<=4
                assert (row['gt'],row['pred'],row['tp'])==(len(t),len(p),hit.sum())
                assert np.allclose(np.sort(d[a[hit],b[hit]]),np.sort(row['hits']),atol=1.e-8)
                if rate==25:
                    q[method]=p[:,:2].tolist()
                    if method=='aware':
                        miss=np.setdiff1d(np.arange(len(t)),a[hit])
                        fp=np.setdiff1d(np.arange(len(p)),b[hit])
                        examples.append(dict(id=i,seed=s,f1=row['f1'],fp=len(fp),fn=len(miss),
                            false_positive_xy=p[fp[:3],:2].tolist(),missed_xy=t[miss[:3]].round(3).tolist(),
                            recon_f1=rows[i,s,25,'recon']['f1']))
(base/'problems/wse/hidden').mkdir(parents=True,exist_ok=True)
(base/'problems/wse/hidden/points.json').write_text(json.dumps(points,separators=(',',':')))
(base/'failures.json').write_text(json.dumps(sorted(examples,key=lambda a:a['f1']),indent=2))
def score(a):
    return 2*a[...,0]/(a[...,1]+a[...,2])
rng=np.random.default_rng(42)
draw=rng.integers(20,size=(10000,20))
stats={}
for rate in rates:
    results={}
    for method in methods:
        v=np.array([[[rows[i,s,rate,method][k] for k in ('tp','gt','pred')] for s in (1,2,3)] for i in range(88,108)])
        total=v.sum((0,1))
        a=next(a for a in summary if a['rate']==rate and a['method']==method)
        assert np.isclose(score(total),a['f1'])
        assert np.isclose(total[0]/total[1],a['recall']) and np.isclose(total[0]/total[2],a['precision'])
        dist=np.concatenate([c['hits'] for c in cases if c['rate']==rate and c['method']==method])
        assert np.isclose(np.mean(dist),a['mean_px']) and np.isclose(np.median(dist),a['median_px'])
        results[method]=v
    def diff(a,b):
        return score(a)-score(b)
    a,b=results['aware'],results['recon']
    boot=diff(a.sum(1)[draw].sum(1),b.sum(1)[draw].sum(1))
    stats[rate]=dict(delta=float(diff(a.sum((0,1)),b.sum((0,1)))),frame_bootstrap_95=np.percentile(boot,[2.5,97.5]).tolist(),
                     by_seed=diff(a.sum(0),b.sum(0)).tolist(),frames_won=int((diff(a.sum(1),b.sum(1))>0).sum()))
print(stats)
(base/'paired.json').write_text(json.dumps(stats,indent=2))
print('540/540 cases verified with independent Hungarian matching, masks and summaries')
