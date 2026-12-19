"""Paired cluster resampling, with a movie group as the unit."""
import numpy as np
def intervals(rows,prior):
    groups=sorted(set(r['group'] for r in rows))
    assert groups==sorted(set(r['group'] for r in prior))
    sample=np.random.default_rng(721247).integers(len(groups),size=(10000,len(groups)))
    def samples(data,col):
        return np.array([sum(r[col] for r in data if r['group']==g) for g in groups])[sample].sum(axis=1)
    def ratio(a,b):
        return np.divide(a,b,out=np.full(a.shape,np.nan),where=b!=0)
    def f1(data):
        return ratio(2*samples(data,'hit'),samples(data,'truth')+samples(data,'claims'))
    def ci(a):
        s=a[np.isfinite(a)]
        lo,hi=np.quantile(s,[.025,.975]) if len(s) else (None,None)
        return dict(low=lo,high=hi,undefined=len(a)-len(s))
    scores=f1(rows)
    out={'f1':ci(scores),'delta':ci(scores-f1(prior))}
    for key,num,den in [('retention','retained','move'),('false_join','joined','replace'),
                        ('reacquisition','reacquired','gap_sites'),('common_rate','linked','shared')]:
        if sum(r[den] for r in rows):
            out[key]=ci(ratio(samples(rows,num),samples(rows,den)))
    return out
