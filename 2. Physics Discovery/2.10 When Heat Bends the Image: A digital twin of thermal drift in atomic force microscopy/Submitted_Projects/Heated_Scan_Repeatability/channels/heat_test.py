"""Deterministic harmonic fixture. No generated history, no draws."""
from pathlib import Path as P
import sys,time
sys.path.insert(0,str(P(__file__).resolve().parent))
import guard as g,trial as z,subset19 as sub,numpy as np
g.health()
assert not g.OUT.exists()
def no(*a,**k):raise ValueError('fixture only')
np.random.default_rng=no
m=z.a.setup()
S=z.obs.prepare(m)
rec=[];t=g.cpu()
for i in (42,43):
    def v(n):return np.cos(2.5*np.arange(n)+i)
    q=dict(i=i,profile=[[0.,0.],[30.,8.],[60.,8.],[115.,0.],[135.,0.]],rate=1+.05*v(1)[0],source=1.+.05*v(36),loads=1.+.05*v(18).reshape((6,3)),bias=.003*v(4))
    for k,r in z.case(S,q,('regular1','regular3')).items():
        assert not r['bad']
        assert all(r['wait']['pooled']<=r['wait'][k]for k in r['wait'])
        assert r['box']<=r['wait']['pooled']
        assert r['counts']['NE']<=9 and r['counts']['SE+NE']<=18
        rec.append(r)
print('per panel s',(g.cpu()-t)/4)
p=np.asarray(q['profile']);_,_,y,b=z.a.readout(q,m)
D=sub.schedule(S.lag,p)
for k in ('NE','SE+NE','SW+SE+NW+NE'):
 ix=sub.PLANS[k];x=y[np.ix_(sub.AGES,ix)];base=b[list(ix)]
 all_values,prior,flag=sub.predict(S.lag,D,ix,x,base,.001)
 assert not flag.any()
 for w in (0,4,20,70,110,229,281):
    n=sum(x<=w for x in sub.AGES)
    vals,_,_=sub.predict(S.lag,D,ix,x[:n],base,.001,last=w)
    np.testing.assert_allclose(vals,all_values[:w+1],rtol=1e-10,atol=1e-9)
 corrupted=x.copy();corrupted[3:]=np.nan
 v2,prev,conf=sub.predict(S.lag,D,ix,corrupted,base,.001)
 assert np.isinf(v2[35:]).all()and conf[35:].all()and not conf[:35].any()
 np.testing.assert_allclose(v2[:35],all_values[:35],rtol=0,atol=1e-9)
class NoDraw:
 def multinomial(self,n,p,size):return np.ones((size,n),int)
stats,cmp,diag=z.stats(rec,NoDraw(),8,lambda:None)
assert len(stats)==33 and len(cmp)==15 and len(diag['primary'])==2
print('PASS observations, causality, missing value rejection, mechanics and paired summaries.')
g.health()
