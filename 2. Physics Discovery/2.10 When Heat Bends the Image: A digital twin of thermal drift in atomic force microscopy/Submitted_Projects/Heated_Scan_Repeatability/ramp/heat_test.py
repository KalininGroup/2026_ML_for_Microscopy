from pathlib import Path as P
import sys
sys.path.insert(0,str(P(__file__).resolve().parent))
import guard as g,trial as z,check_ramp20,numpy as np
g.health()
def no(*a,**k):raise ValueError('No draw on a preflight')
np.random.default_rng=no
m=z.a.setup();gate=z.detect.prepare(m)
check_ramp20.check(m,gate)
y=z.response(m,np.array([.95,1.,1.05]),np.stack([np.ones(36)*v for v in (.95,1.,1.05)]))
assert y.shape==(3,13,20,4)
a=z.first(gate,y,.001)
assert (a[:,0]==21).all()
for i in range(1,21):
 b=z.first(gate,y[:,:,:i,:],.001)
 np.testing.assert_array_equal(b,np.where(a<=i,a,21))
r,e,s=z.analyse(np.stack([a,a]),np.ones((4,3)))
assert len(e)==12 and len(r)==24
print('PASS transition check, complete time-prefix and table checks',g.cpu())
g.health()
