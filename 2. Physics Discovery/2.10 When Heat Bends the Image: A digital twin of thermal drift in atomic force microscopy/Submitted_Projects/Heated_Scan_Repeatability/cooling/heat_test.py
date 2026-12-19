"""No draw against this study's population. Fixed artificial trapezoid with harmonic loads."""
import sys
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent))
import guard as g,trial as z, rescan15 as a, numpy as np
g.health()
def nodraw(*args,**kw):raise RuntimeError('synthetic fixture only')
np.random.default_rng=nodraw
m=a.setup();G=z.modal.prepare(m);data=[];fixtures=[]
for i in range(12):
    def rot(n):return np.sin(np.arange(n)*1.11+i)
    q=dict(i=i,profile=[[0.,0.],[30.,8.],[60.,8.],[115.,0.],[135.,0.]],rate=1+rot(1)[0]*.05,source=1.+.05*rot(36),loads=1.+.05*rot(18).reshape((6,3)),bias=.003*rot(4))
    if i==0:q.update(rate=1.,source=np.ones(36),loads=np.ones((6,3)),bias=np.zeros(4))
    p,r,c,y,b,tr,mon=z.data(q,m)
    data.append((p,y,b,tr,a.predict(m,p,y,b)['nominal']));fixtures.append(q)
model=z.feat.fit(m,iter(data))
vals=[]
for p,y,b,tr,nom in data:
    v,t,ff=z.online(m,G,p,y,b,model)
    assert not ff
    w=a.first_safe(tr)
    vals.append(z.extrema(t,w))
    x,y2,ff=z.online(m,G,p,y+np.where(a.TICKS>200,.001,0)[:,None],b,model)
    for rules,check in [(v,x),(t,y2)]:
        for name,value in rules.items():
            assert np.allclose(value[:201],check[name][:201],rtol=1e-9,atol=1e-10),name
L,k,alpha=z.cuts(np.tile(np.array(vals),(171,1))[:2048],2048)
print('fixture',k,alpha,z.floor16.corner_condition(m),flush=True)
start=g.cpu()
for i,q in enumerate(fixtures):
 e,d,b=z.tests(i,q,m,G,model,L,i%2)
 assert not e['conflicts'] and e['direct_gap_nm']<1e-8 and e['release_excess']<1e-8
 assert d['oracle']<=d['mechanics_floor']<=d['observer']<=d['HF']
 assert d['cap_hybrid']<=d['observer']
 print(i,*(d[k]for k in ('oracle','mechanics_floor','observer','HF')),flush=True)
print('per evaluation', (g.cpu()-start)/12)
g.health()
# Exercise output aggregation on identical synthetic clock values.
keys=list(d)
ns=32
# Drop stress columns, which are not primary competitors.
keys=[k for k in keys if not k.startswith('noise')]
wait=np.tile(np.array([d[k]for k in keys]),(ns,1))
values=np.tile(np.array([b[k]for k in keys]),(ns,1))
pre=np.full(ns,135)
tally,w,duration,bad=z.stats(wait,values,pre,np.full(ns,e['oracle']),keys)
class Constant:
    def multinomial(self,n,p,size):return np.ones((size,n))
np.random.default_rng=lambda seed:Constant()
c=z.compare(keys,duration,bad,w,pre,12,None,lambda:None)
assert len(c)==10 and c[5]['candidate']=='cap_hybrid'
print('dry summaries OK',len(tally),len(c))
