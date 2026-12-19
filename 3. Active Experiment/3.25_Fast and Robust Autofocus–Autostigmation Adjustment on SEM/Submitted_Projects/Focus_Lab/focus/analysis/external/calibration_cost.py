"""Post hoc calibration sensitivity on archive 0 only. No test images or updates to the policy."""
from pathlib import Path
import itertools,sys,math,json
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import external as e
e.cv2.setNumThreads(1)
src,out=map(Path,sys.argv[1:])
out.mkdir(exist_ok=False)
rows,hashes=e.extract(src,0)
rows=[r for r in rows if abs(r['wd'])<5]
x=e.matrix(rows,'pair')
y=e.matrix(rows,'target')
groups=list(e.groups(rows).values())
A=np.stack([x[ix].T@y[ix]/len(ix)for ix in groups])
assert len(A)==22 and len(rows)==55
# C[i,j] is mean cosine on held series j after calibration subset i.
rng=np.random.default_rng(325)
report=[]
for k in (1,2,4,8,16,21):
    draws=[]
    for j in range(len(A)):
        train=np.delete(np.arange(len(A)),j)
        if math.comb(len(train),k)<=2000:
            samples=np.array(list(itertools.combinations(train,k)))
        else:
            samples=np.array([rng.choice(train,size=k,replace=False)for _ in range(2000)])
        assert not (samples==j).any()
        u,s,vt=np.linalg.svd(A[samples].mean(axis=1))
        m=u@vt
        dots=np.einsum('ijk,jk->i',m,A[j])
        sizes=np.array(list(map(len,groups)))[samples].sum(1)
        draws.append(np.stack([dots,(dots<0).astype(float),sizes],axis=1))
    v=np.array(draws)
    report.append(dict(calibration_series=k,subsets_per_held_series=len(samples),mean_labelled_pairs=float(v[:,:,2].mean()),equal_series_mean=float(v[:,:,0].mean()),worst_held_series_mean=float(v[:,:,0].mean(axis=1).min()),fraction_negative=float(v[:,:,1].mean())))
print(report,flush=True)
(out/'calibration_cost.json').write_text(json.dumps(report,indent=2))

