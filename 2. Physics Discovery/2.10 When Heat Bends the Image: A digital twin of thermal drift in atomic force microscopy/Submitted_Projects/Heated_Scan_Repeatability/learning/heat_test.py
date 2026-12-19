from pathlib import Path as P
import sys
sys.path.insert(0,str(P(__file__).resolve().parent))
import guard as g,trial as z,numpy as np
g.health()
def no(*a,**k):raise ValueError('no trial')
np.random.default_rng=no
m=z.a.setup();S=z.ctl.prepare(m);K=z.simple19.prepare(m)
q=dict(i=1,profile=[[0.,0.],[30.,8.],[60.,8.],[115.,0.],[135.,0.]],rate=1.,source=np.ones(36),loads=np.ones((6,3)),bias=.002*np.ones(4))
p,r,c,y,b,tr,mon,H=z.inputs(m,q);truth=z.a.first_safe(tr)
_,d=z.perturbation('regular1',1.18,H)
nom=z.a.predict(m,p,y[H:],b)['nominal']
fit=z.features16.fit(m,[(p,y[H:]+d[H:],b,tr,nom)])
groups=[]
for k in z.groups_all():
 e,dt=z.perturbation(k,.3,H)
 v,fl=z.scores(S,K,p,y+dt,b,e,fit)
 assert not fl.any() and v.shape==(4,1801)
 cuts=np.min(v[:,:truth],axis=1)
 rank,limit=z.calibrate(np.tile(cuts,(1536,1)))
 w=z.actions(v,limit)
 assert all(x>=truth for x in w.values())
 u=dict(prior_s=H,oracle=truth,conflict=0,**w)
 for x,t in w.items():u[x+'_nm']=tr[t]
 groups.append(u)
class Dummy:
 def multinomial(self,n,p,size):return np.ones((size,n),int)
stats,terms,ok=z.score_list(groups,8,Dummy(),lambda:None)
assert len(stats)==5 and len(terms)==4
print('PASS score arrays, safety ranks, clocks, empirical and physical crossings',rank)
g.health()
