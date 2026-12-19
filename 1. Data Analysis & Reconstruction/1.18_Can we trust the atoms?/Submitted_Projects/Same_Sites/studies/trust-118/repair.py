"""Post hoc, after results were seen. The registered cutoff margin has no upper limit. On images whose 1st and 99th
percentiles coincide the finder's scaled map reaches about 1e12, which wrecked the scaling of that feature in the registered fit.
Here the margin is clipped to [-0.25, 1.75], the range of a normally scaled map, and everything else is unchanged.
Usage: python -E -B repair.py"""
import json,runpy,io,contextlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
with contextlib.redirect_stdout(io.StringIO()):E=runpy.run_path(str(here/'evaluate.py'))
col=E['col'];per_parent=E['per_parent'];sc=E['sc'];fit=E['fit']
def clip(c):
    c=dict(c);X=c['X'].copy();X[:,1]=np.clip(X[:,1],-.25,1.75);c['X']=X;return c
def sub(c,keep):return {k:(v[keep] if isinstance(v,np.ndarray) and len(v)==len(keep) else v) for k,v in c.items()}
def rates(score,c):
    tie=np.random.default_rng(118).permutation(len(c['real']));R=per_parent(score,c,tie);gs=sorted(R);return np.array([100*R[g][1]/R[g][0] for g in gs])
dev=E['dev'];raw=dev['X'][:,1];print('dev candidates with margin above 1.75: %d of %d, in %d parents'%((raw>1.75).sum(),len(raw),len(set(dev['group'][raw>1.75]))))
A=sub(clip(dev),E['inA']);m=fit(A['X'],A['real'].astype(float));m['threshold']=float(np.median(sc(A['X'],m)))
print('weights',dict(zip(('confidence','margin','disagreement','count difference'),np.round(m['weights'],3))));out={'model':m}
for tag,c in(('dev second half',sub(clip(dev),~E['inA'])),('synthetic',clip(E['syn'])),('wei',clip(E['cohort']('wei'))),('bfo',clip(E['cohort']('bfo'))),('experimental',clip(E['cohort']('experimental')))):
    meth=rates(sc(c['X'],m),c);bs=np.random.default_rng(11800).integers(0,len(meth),(2000,len(meth)));out[tag]={'method':float(meth.mean())};print('\n%s: repaired method %.2f'%(tag,meth.mean()))
    for n,k in col.items():
        tr={s:rates(s*A['X'][:,k],A).mean() for s in(1.,-1.)};best=max(tr,key=tr.get);r=rates(best*c['X'][:,k],c);d=meth-r;lo,hi=np.percentile(d[bs].mean(1),[2.5,97.5])
        out[tag][n]=dict(sign=best,score=float(r.mean()),method_minus=float(d.mean()),lo=float(lo),hi=float(hi),method_better=bool(d.mean()>=3 and lo>0))
        print('  %-24s sign %+d  %6.2f   method minus %+6.2f [%+.2f, %+.2f] %s'%(n,best,r.mean(),d.mean(),lo,hi,'BETTER' if out[tag][n]['method_better'] else ''))
(here/'repair.json').write_text(json.dumps(out,indent=1,default=float))
