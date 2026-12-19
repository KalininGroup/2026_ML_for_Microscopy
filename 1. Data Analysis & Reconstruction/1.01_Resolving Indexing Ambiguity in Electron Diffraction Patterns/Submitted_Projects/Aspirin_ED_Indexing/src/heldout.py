"""Held-out resolution statistic: solve two random halves of the frames separately, align one global sign,
then correlate D = I(hkl) - I(lkh) (2/m merge) between halves. Twinned or random data give ~0."""
import numpy as np, ambiguity, merge
from cell import *
def delta(fr):
    m=merge.merged(merge.table(fr)).set_index(['H','K','L']).I; K=np.array(m.index.tolist()); K2=canon(K@SWAP.T)
    k=np.array([tuple(x) in m.index and tuple(x)>tuple(y) for x,y in zip(K2,K)]); a=m.values[k]; b=m.loc[[tuple(x) for x in K2[k]]].values
    return dict(zip(map(tuple,K[k]),a-b))
def heldout(U,seed=0,nrep=5):
    out=[]
    for r in range(nrep):
        rng=np.random.default_rng(seed+r); h=rng.random(len(U))<.5; D=[]
        for part in (h,~h):
            V=[dict(f) for f,k in zip(U,part) if k]; ambiguity.normalise(V); s,z,_=ambiguity.solve(V,nstart=10,seed=seed+r); D.append(delta(merge.apply(V,s)))
        c=[k for k in D[0] if k in D[1]]; a=np.array([D[0][k] for k in c]); b=np.array([D[1][k] for k in c]); out.append((abs(np.corrcoef(a,b)[0,1]),len(c)))
    return float(np.mean([o[0] for o in out])),float(np.std([o[0] for o in out])),int(np.mean([o[1] for o in out]))
