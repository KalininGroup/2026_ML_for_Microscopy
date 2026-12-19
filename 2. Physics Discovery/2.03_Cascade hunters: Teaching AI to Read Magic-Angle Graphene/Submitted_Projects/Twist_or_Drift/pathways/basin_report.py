"""Recheck convergence and spectral distances without the raw simulation tree."""
import numpy as np
from pathlib import Path
import argparse,json
def report(records):
    assert len(records)==96
    def tv(a,b):
        for x in (a,b):assert abs(sum(x)-1)<1e-9 and min(x)>=0
        return float(.5*abs(np.asarray(a)-np.asarray(b)).sum())
    spread={};scores={};failures=[]
    for c in 'PQRS':
        for sign in (-1,1):
            bound=280
            for k in range(2,13,2):
                x=280+sign*k
                a,b=[records[f'{c}_{x}_{d}']for d in 'UD']
                for z in (a,b):
                    assert abs(z['filling']-x/100.)<1e-10
                    if z['converged']:
                        assert z['cpu_error']<5e-9 and z['dsig']<5e-4 and z['ddm']<5e-5
                        valid=z['filling_error']<2e-6 and z.get('next_dsig',1)<5e-4 and z.get('next_ddm',1)<5e-5
                        assert z['valid']==valid
                    else:assert not z['valid']
                rec=dict(verdict='incomplete')
                if a['valid'] and b['valid']:
                    v=tv(a['profile'],b['profile'])
                    rec.update(tv=v,native=tv(a['fine'],b['fine']),d_mu=abs(a['mu']-b['mu']),
                        verdict='split' if v>.05 else 'single')
                    if v>.05 and x-bound==2*sign:bound=x
                else:failures.append([c,x])
                scores[f'{c}_{x}']=rec
            spread.setdefault(c,[]).append(bound/100)
    main=[scores[f'{c}_{x}']['verdict']for c in 'PQ'for x in (278,282)]
    return dict(pairs=scores,ranges=spread,main=main,
        primary='fails'if 'single'in main else 'inconclusive'if 'incomplete'in main else 'passes',
        converged=sum(t['converged']for t in records.values()),trusted=sum(t['valid']for t in records.values()),
        max_cpu=max(t.get('cpu_error',0)for t in records.values()),missing=failures)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    a=p.parse_args()
    d=report(json.loads((a.folder/'trials.json').read_text()))
    old=json.loads((a.folder/'summary.json').read_text())
    for k,row in d['pairs'].items():
        for key in ('tv','native'):
            if key in row:assert abs(row.pop(key)-old['pairs'][k].pop(key))<1e-12
    assert old==d
    print(d['primary'],d['ranges'])
