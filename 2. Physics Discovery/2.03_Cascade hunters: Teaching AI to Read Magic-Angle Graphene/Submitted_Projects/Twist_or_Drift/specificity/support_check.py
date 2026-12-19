"""Remove whole sets with any extrapolated coordinate. Original calls remain unchanged."""
from pathlib import Path
import numpy as np
from stats_origin import auc
import argparse, csv, gzip, json
from collections import defaultdict

def retained(path,n):
    groups=defaultdict(list)
    with gzip.open(path,'rt',newline='') as f:
        for d in csv.DictReader(f):
            key=tuple(int(d[k]) for k in ('source','rep','drift'))
            groups[key].append(d)
    selected=[]
    for group in groups.values():
        code='change' if n==4 else 'code'
        assert len(group)==2*n and len(set((row[code],row['render']) for row in group))==2*n
        if not any(int(row['outside']) for row in group):selected.extend(group)
    return dict(blocks=len(groups),retained=len(selected)//(2*n),dropped=len(groups)-len(selected)//(2*n)),selected

def report(table,n):
    summary,d=retained(table,n)
    for it,tag in enumerate(('native','uniform')):
        cases=[q for q in d if int(q['render'])==it]
        y=np.array([int(q['change' if n==4 else 'code']) for q in cases])
        fam=np.array([int(q['family']) if n==8 else int(q['eps10'])*100+int(q['ratio100']) for q in cases])
        ids=np.unique(fam)
        assert len(ids)==12
        z=dict(n=len(y),scores={})
        for method in (('learned','physical','registered') if n==4 else ('mixed','single','physical')):
            score=np.array([float(q['s_'+method]) for q in cases])
            t={}
            for name,select,truth in ([('all',y>=0,y==1),('stable',y<=1,y==1),('rivals',y>0,y==1)] if n==4 else
                                   [(v,y//2==i,y%2==1) for i,v in enumerate(('stable','epsilon','hopping','both'))]):
                t[name]=float(np.mean([auc(truth[(fam==g)&select],score[(fam==g)&select]) for g in ids]))
            if n==8:t['conditional']=float(np.mean([t[k] for k in ('epsilon','hopping','both')]))
            z['scores'][method]=t
        summary[tag]=z
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--single',type=Path,required=True)
    p.add_argument('--mixed',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    o={k:report(a.single/(k+'.csv.gz'),4) for k in ('bias33','both33')}
    o['mixed']=report(a.mixed/'estimates.csv.gz',8)
    if a.verify:assert json.loads(a.output.read_text())==o
    else:a.output.write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for k,t in o.items():
        name='mixed' if k=='mixed' else 'learned'
        i='conditional' if k=='mixed' else 'all'
        print(k,t['retained'],'of',t['blocks'],'AUC',t['native']['scores'][name][i],t['uniform']['scores'][name][i])
