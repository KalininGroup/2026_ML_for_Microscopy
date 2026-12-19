"""Paired feature-level comparison on both the established and new checks."""
import numpy as np
import csv
def read(path):
    with open(path,encoding="utf-8-sig",newline="") as fp:
        return list(csv.DictReader(fp))
from b3.confidence import NAMES
from b3.model import infer
from q2.model import DATA as OLD,OUT as PREVIOUS,Recognition as Q2

from m6.sem_data import write
from pipeline import cpu
from .model import OUT,DATA,Recognition


def compare():
    cpu(4)
    heads={'Q2':Q2(),'Q3':Recognition()}
    rows=[]
    for group,path,source in [('single',OLD,PREVIOUS/'scenes.csv'),('combined',DATA,OUT/'added.csv')]:
        with np.load(path/'quality_check.npz') as z:
            features,y,v=[z[k] for k in ('x','y','ok')]
        meta=[r for r in read(source) if r['role']=='check']
        assert len(meta)==len(y)
        for name,model in heads.items():
            raw=np.stack([infer(model.model,x) for x in features])
            for j,label in enumerate(NAMES):
                p=np.interp(raw[...,j],*model.knots[j])
                threshold=.95 if j<2 else model.thresholds[j-2]
                for kind in ['all']+sorted(set(r['kind'] for r in meta)):
                    valid=v[:,j]&np.array([kind=='all' or kind==r['kind'] for r in meta])[:,None,None]
                    truth=y[:,j][valid]>0
                    pred=p[valid]>=threshold
                    t,f,h=truth.sum(),pred.sum(),(truth&pred).sum()
                    rows.append(dict(group=group,kind=kind,model=name,field=label,n=len(truth),truth=t,flagged=f,
                        precision=h/f if f else '',recall=h/t if t else '',f1=2*h/(t+f) if t else '',
                        fpr=(f-h)/(len(truth)-t) if t<len(truth) else '',brier=((p[valid]-truth)**2).mean()))
    write(OUT/'comparison.csv',rows)



if __name__=='__main__':
    compare()
