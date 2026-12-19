"""Fixtures independent of the assessment. Nothing sampled or fitted."""
from pathlib import Path as P
import sys,time
sys.path.insert(0,str(P(__file__).resolve().parent))
import guard as g,trial as z,numpy as np,controller19 as c
g.health();assert not g.OUT.exists()
def no(*a,**k):raise ValueError('no draws in fixtures')
np.random.default_rng=no
S=c.prepare(z.a.setup());records=[]
t=g.cpu()
for k in range(4):
    def v(n):return np.cos(2.5*np.arange(n)+k)
    q=dict(i=15+k,profile=[[0.,0.],[30.,8.],[60.,8.],[115.,0.],[135.,0.]],rate=1+.05*v(1)[0],source=1.+.05*v(36),loads=1.+.05*v(18).reshape((6,3)),bias=.003*v(4))
    if k==1:q.update(profile=[[0.,0.],[25.,5.],[74.,9.],[117.,4.],[203.,13.],[398.,0.]],rate=.95)
    if k==3:q.update(profile=[[0.,0.],[20.,1.],[54.,2.],[94.,0.]],rate=1.05)
    groups=z.one(S,q,z.PANELS[k:k+1],True)
    for name,r in groups.items():
        print(k, 'cpu',g.cpu()-t, 'batch',r['all_s'],'reference', r['wait']['control'], 'complete',r['wait']['complete'],'east',r['wait']['east'],'status',r['witness']['lp_status'])
        assert not r['conflict'] and not r['contradiction'],r
        assert r['box']<=r['lower']<=r['wait']['pooled']<=r['wait']['complete']<=r['wait']['control']
        assert r['wait']['east']>=r['wait']['pooled']and r['counts']['east']<=18
        records.append(r)
p,rate,co,y,b,u=z.live_data(S.m,q);H=int(p[-1,0])
f,bad=c.full(S,p,y,b,.001)
cmd=c.kernel18.command(S.prev.forward,p,1801)
bills=c.packets(p,y,b)
r=c.scheduled(S,p,bills,b,.001,cmd,1800)
for w in (0,11,32,63,64,100,231,501):
    cut=y[:H+w+1]
    prefix,flag=c.full(S,p,cut,b,.001)
    for key in prefix:np.testing.assert_allclose(prefix[key],f[key][:w+1],atol=1.e-8,rtol=1.e-10)
    x=c.scheduled(S,p,c.packets(p,cut,b),b,.001,cmd[:w+1],w)
    for key in x:np.testing.assert_allclose(x[key],r[key][:w+1],atol=1.e-8,rtol=1.e-10)
bad_y=y.copy();bad_y[H+64:]=np.nan
foo,bbb=c.full(S,p,bad_y,b,.001)
assert bbb[64:].all()and not bbb[:64].any()and np.all(np.isinf(foo['complete'][64:]))
class Locked:
 def multinomial(self,n,p,size):return np.ones((size,n),int)
rows,cmp,diag=z.stats(records,Locked(),12,lambda:None)
assert len(rows)==14 and len(cmp)==15 and sum(r['fail']for r in rows)==0
g.health();print('PASS component shapes, timestamps, fabricated examples, bounds, prefixes, LP traces and billing',g.cpu())
