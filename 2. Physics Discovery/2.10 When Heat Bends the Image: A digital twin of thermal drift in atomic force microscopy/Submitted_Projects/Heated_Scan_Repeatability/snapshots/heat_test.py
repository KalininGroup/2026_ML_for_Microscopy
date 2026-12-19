from pathlib import Path as P
import sys
sys.path.insert(0,str(P(__file__).resolve().parent))
import guard as g,trial as z,check_snapshot20 as check,numpy as np
g.health()
def no(*a,**k):raise ValueError('No draws on this fixture')
np.random.default_rng=no
assert not g.OUT.exists()
m=z.a.setup();S=z.ctl.prepare(m);check.check(m,S.simple)
records=[];now=g.cpu()
for j in range(3):
    def v(n):return np.cos(2.5*np.arange(n)+j)
    q=dict(i=8+j,profile=[[0.,0.],[30.,8.],[60.,8.],[115.,0.],[135.,0.]],rate=1+.05*v(1)[0],source=1.+.05*v(36),loads=1.+.05*v(18).reshape((6,3)),bias=.003*v(4))
    if j==1:q.update(profile=[[0.,0.],[25.,5.],[74.,9.],[117.,4.],[203.,13.],[398.,0.]],rate=.95)
    if j==2:q.update(profile=[[0.,0.],[20.,1.],[54.,2.],[94.,0.]],rate=1.05)
    for label,r in z.one(S,q,z.PANELS[:2]).items():
        assert not r['bad'] and min(r['wait'].values())==r['wait']['pooled']>=r['box']
        assert r['counts']['eight_SE+NE']<=18
        assert max(r['err'].values())<=1.
        assert r['wait']['pooled']<=r['wait']['previous']
        records.append(r)
print('sec per panel',(g.cpu()-now)/len(records))
class Fixed:
 def multinomial(self,n,p,size):return np.ones((size,n),int)
tab,test,diag=z.stats(records,Fixed(),7,lambda:None)
assert len(test)==16 and len(diag['primary'])==2 and not diag['fails']
print('PASS synthetic profiles, 2 clocks, 15 masks, reported counts, paired outputs',g.cpu())
g.health()
