"""Recompute the complete panel from coordinates with independent linear assignment."""
import hashlib, json, sys, csv
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

root=Path(__file__).resolve().parent
src=Path(sys.argv[1])
prior=Path(sys.argv[2]) if len(sys.argv)>2 else None
def read(name): return json.loads((root/name).read_text())
def write(name,obj): (root/name).write_text(json.dumps(obj,indent=2)+'\n')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
lock=read('lock.json')
methods=('classical','recon','aware','direct')
rates=(10,25,50)
for name,digest in lock['files'].items(): assert sha(root/name)==digest
for method in methods:
    item=lock[method]
    if item['step']: assert sha(root/f"{method}-{item['step']}.pt")==item['sha']
    if method!='direct': assert item==read('prior.json')[method]
for name in ['images.sha256','bbox.sha256']:
    hashes=set()
    for line in (root/name).read_text().splitlines():
        digest,path=line.split()
        assert sha(src/path)==digest
        hashes.add(digest)
    assert len(hashes)==107
v=read('validation.json')
assert len(v)==9
best=max((row for row in v if row['rate']==25),key=lambda row:row['f1'])
assert best['step']==lock['direct']['step']
assert {str(row['rate']):row['threshold'] for row in v if row['step']==best['step']}==lock['direct']['thresholds']
pred=np.load(root/'predictions.npz')
if prior:
    old=np.load(prior/'predictions.npz')
    assert len(old.files)==540 and all(np.array_equal(old[k],pred[k]) for k in old.files)
    print('All 540 prior peak arrays identical including scores')
cases=read('cases.json')
rows={(c['id'],c['seed'],c['rate'],c['method']):c for c in cases}
summary=read('summary.json')
assert len(rows)==len(cases)==len(pred.files)==720 and len(summary)==12
frames=range(88,108)
seeds=(1,2,3)
points={}
failures=[]
for i in frames:
    t=np.loadtxt(src/f'bbox/{i}.txt')[:,1:3]*1024
    for s in seeds:
        q=points[f'{i}_{s}']=dict(truth=t.tolist())
        ranks=np.random.default_rng([20261216,s,i]).permutation(1024**2)
        for rate in rates:
            mask=ranks<round(1024**2*rate/100)
            digest=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest()
            found={}
            for method in methods:
                row=rows[i,s,rate,method]
                assert row['mask_sha']==digest and row['observed']==mask.sum() and row['ms']>0
                p=pred[f'{method}_{i}_{s}_{rate}']
                assert np.isfinite(p).all() and (p[:,2]>=lock[method]['thresholds'][str(rate)]).all()
                d=cdist(t,p[:,:2])
                a,b=linear_sum_assignment(np.where(d<=4,d,1e6))
                hit=d[a,b]<=4
                assert (row['gt'],row['pred'],row['tp'])==(len(t),len(p),hit.sum())
                assert np.allclose(np.sort(d[a[hit],b[hit]]),np.sort(row['hits']),atol=1.e-8)
                assert np.isclose(row['f1'],2*hit.sum()/(len(t)+len(p)))
                if rate==25: q[method]=p[:,:2].tolist()
                found[method]=set(a[hit])
                if method=='direct':
                    miss=np.setdiff1d(np.arange(len(t)),a[hit])
                    fp=np.setdiff1d(np.arange(len(p)),b[hit])
                    failures.append(dict(id=i,seed=s,rate=rate,f1=row['f1'],fp=len(fp),fn=len(miss),
                        false_positive_xy=p[fp,:2].tolist(),missed_xy=t[miss].round(5).tolist(),
                        aware_only=len(found['aware']-found['direct']),direct_only=len(found['direct']-found['aware']),
                        aware_f1=rows[i,s,rate,'aware']['f1']))
hidden=root/'problems/wse/hidden'
if hidden.is_dir(): (hidden/'points.json').write_text(json.dumps(points,separators=(',',':')))
failures.sort(key=lambda c:(c['rate'],c['f1']))
write('failures.json',failures)
def score(a): return 2*a[...,0]/(a[...,1]+a[...,2])
draw=np.random.default_rng(42).integers(20,size=(10000,20))
stats={}
frame_rows=[]
for rate in rates:
    results={}
    for method in methods:
        v=np.array([[[rows[i,s,rate,method][k] for k in ('tp','gt','pred')] for s in seeds] for i in frames])
        total=v.sum((0,1))
        a=next(a for a in summary if a['rate']==rate and a['method']==method)
        assert np.isclose(score(total),a['f1'])
        assert np.isclose(total[0]/total[1],a['recall']) and np.isclose(total[0]/total[2],a['precision'])
        c=[x for x in cases if x['rate']==rate and x['method']==method]
        dist=np.concatenate([x['hits'] for x in c])
        assert np.isclose(np.mean(dist),a['mean_px']) and np.isclose(np.median(dist),a['median_px'])
        assert np.allclose(np.percentile([x['ms'] for x in c],[50,90]),[a['ms_p50'],a['ms_p90']])
        results[method]=v
    a,b=results['direct'],results['aware']
    def diff(a,b): return score(a)-score(b)
    boot=diff(a.sum(1)[draw].sum(1),b.sum(1)[draw].sum(1))
    by_frame=diff(a.sum(1),b.sum(1))
    for j,i in enumerate(frames):
        line=dict(rate=rate,frame=i)
        for method in methods:
            val=results[method][j].sum(0)
            line.update({method+'_'+k:int(x) for k,x in zip(('tp','gt','pred'),val)})
            line[method+'_f1']=float(score(val))
        line['direct_minus_aware']=by_frame[j]
        frame_rows.append(line)
    stats[rate]=dict(delta=float(diff(a.sum((0,1)),b.sum((0,1)))),frame_bootstrap_95=np.percentile(boot,[2.5,97.5]).tolist(),
        by_seed=diff(a.sum(0),b.sum(0)).tolist(),frames_won=int((by_frame>0).sum()),masks_won=int((diff(a,b)>0).sum()),
        **{k:sum(c[k] for c in failures if c['rate']==rate) for k in ('direct_only','aware_only')})
with (root/'frames.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=frame_rows[0])
    writer.writeheader()
    writer.writerows(frame_rows)
write('paired.json',stats)
print(stats)
print('720/720 cases passed independent Hungarian matching, masks, aggregates, localization and runtime')
