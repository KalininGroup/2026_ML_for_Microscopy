"""Source-level fixtures. Never instantiate a generated session."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import guard as g,trial as t,check18,check_kernel18
g.health()
def no(*args,**kwargs):raise AssertionError("No draws in preflight")
np.random.default_rng=no
m=t.a.setup()
check_kernel18.check(m)
check18.verify()
S=t.ctl.prepare(m)
samples=[];t0=g.cpu()
for j in range(6):
    def v(n):return np.cos(2.5*np.arange(n)+j)
    q=dict(i=j,profile=[[0.,0.],[30.,8.],[60.,8.],[115.,0.],[135.,0.]],rate=1+.05*v(1)[0],source=1.+.05*v(36),loads=1.+.05*v(18).reshape((6,3)),bias=.003*v(4))
    if j>2:q['profile']=[[0.,0.],[20.,1.],[45.,14.],[73.,4.],[144.,13.],[263.,0.]]
    labels=t.PANELS[:2]if j<3 else t.PANELS[2:]
    res=t.one(S,q,labels)
    for k,(row,peak)in res.items():
        assert not row['conflict']and not row['protected_faults']and row['max_excess']<1e-8,(k,row)
        assert row['oracle']<=row['box']<=row['combined']<=row['union_control']<=row['observer16']
        samples.append((row,peak))
print('fixture s/perturbed profile',(g.cpu()-t0)/len(samples),'max batch',max(r['batch_s']for r,_ in samples))
p,r,c,y,b=np.asarray(q['profile']),*t.a.readout(q,m)
all0,bb=t.ctl.bounds(S,p,y,b,.001)
for n in [1,5,36,180,260,361]:
 pre,conf=t.ctl.bounds(S,p,y[:n],b,.001)
 for k in pre:np.testing.assert_allclose(all0[k][:n],pre[k],atol=1.e-8,rtol=1.e-9)
y[201:]=np.nan
masked,bad=t.ctl.bounds(S,p,y,b,.001)
assert all(np.all(np.isinf(v[201:])) for v in masked.values())
assert bad[201:].all()
class Locked:
 def multinomial(self,n,p,size):return np.ones((size,n),int)
stats,comp,diag=t.tabulate(samples,9,None,lambda:None,rng=Locked())
assert len(comp)==8 and len(stats)==15 and diag['n']==15
g.health()
print('PASS synthetic thermal fixture, 5 perturbations, response bounds, timing, prefix, conflict and bootstrap logic')
