"""Post hoc, after results were seen. Checks whether the registered sign rule handicapped a baseline.
Each single signal is scored with both signs; the sign is then chosen by the primary metric on the first dev half.
Usage: python -E -B posthoc.py"""
import json,runpy,io,contextlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):E=runpy.run_path(str(here/'evaluate.py'))
m=E['m'];col=E['col'];per_parent=E['per_parent'];sc=E['sc']
def rates(score,c):
    tie=np.random.default_rng(118).permutation(len(c['real']));R=per_parent(score,c,tie);gs=sorted(R);return gs,np.array([100*R[g][1]/R[g][0] for g in gs])
def sub(c,keep):return {k:(v[keep] if isinstance(v,np.ndarray) and len(v)==len(keep) else v) for k,v in c.items()}
dev=E['dev'];A=sub(dev,E['inA']);out={}
bs=None
for tag,c in(('synthetic',E['syn']),('wei',E['cohort']('wei')),('bfo',E['cohort']('bfo'))):
    gs,meth=rates(sc(c['X'],m),c);bs=np.random.default_rng(11800).integers(0,len(gs),(2000,len(gs)));out[tag]={'method':float(meth.mean())}
    print('\n%s: method %.2f'%(tag,meth.mean()))
    for n,k in col.items():
        tr={s:rates(s*A['X'][:,k],A)[1].mean() for s in(1.,-1.)};best=max(tr,key=tr.get)
        _,r=rates(best*c['X'][:,k],c);d=meth-r;b=d[bs].mean(1);lo,hi=np.percentile(b,[2.5,97.5])
        out[tag][n]=dict(sign=best,registered_sign=m['signs'][k],train=tr[best],score=float(r.mean()),method_minus=float(d.mean()),lo=float(lo),hi=float(hi),method_better=bool(d.mean()>=3 and lo>0))
        print('  %-24s sign %+d (registered %+d)  %6.2f   method minus %+6.2f [%+.2f, %+.2f] %s'%(n,best,m['signs'][k],r.mean(),d.mean(),lo,hi,'BETTER' if out[tag][n]['method_better'] else ''))
(here/'posthoc.json').write_text(json.dumps(out,indent=1,default=float))
