"""Physics and interface fixtures. No experimental labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import numpy as np
from features import local,displacement,norm
base=np.array([[[61.,62.],[41,42],[41,82],[81,42],[81,82]]])
assert norm(displacement(base+np.array([.5,-1.])))[0]==0.
one=base.copy();one[:,0,0]+=.8
assert np.isclose(norm(displacement(one))[0]*15.625,12.5)
one=base.copy();one[:,1,0]+=.8
assert np.isclose(norm(displacement(one))[0]*15.625,3.125)
rng=np.random.default_rng(118)
e=rng.standard_normal((80000,5,2))
d=displacement(e)
assert np.allclose(np.var(d,axis=0),1.25,atol=.02)
assert np.max(np.abs(displacement(e+np.array([[[6.,8.]]]))-d))<1e-12
Y,X=np.mgrid[0:128,0:128]
z=np.exp(-((X-61.5)**2+(Y-62)**2)/6)
p=base[0,:1]
a=local(z,p,15.625)
b=local(20+3*z,p,15.625)
assert np.allclose(a[0],b[0]) and a[0][0,0]>0 and abs(a[0][0,1])<1e-8
assert np.isfinite(np.concatenate([v.ravel() for v in local(z*0,p,15.625)])).all()
print('Passed shared shift, centre, corner, iid variance, intensity, sign and flat-region checks.')
