from pathlib import Path as P
import sys
sys.path.insert(0,str(P(__file__).resolve().parent))
import guard as g
g.health()
import numpy as np, check_simple19 as s,check19 as q,rescan15 as a
def no(*a,**k):raise AssertionError('fixtures only')
np.random.default_rng=no
s.check(a.setup())
print('after simple',g.cpu())
q.check()
print('after signed',g.cpu())
g.health()
import check_witness19
check_witness19.check(a.setup())
g.health()
