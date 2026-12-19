"""Only fabricated arrays. No dataset pixels or scores."""
from pathlib import Path
import sys
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
root=Path(__file__).parent.resolve()
sys.path.insert(0,str(root))
import detector as M,starter_fast as F
import numpy as np
from scipy import ndimage as ndi
from atoms_challenge import baseline,metrics
from matching import match
def run():
 rng=np.random.default_rng(42)
 mx=0
 for i in range(24):
  x=np.zeros((32,32),np.float32)if not i else rng.integers(0,6,(32,32)).astype('f4')/5
  z=M.locate(x)
  labels,count=ndi.label(x>=.1,np.ones((3,3),bool))
  expected=np.asarray([ndi.center_of_mass((labels==j)*x)[::-1]for j in range(1,count+1)]).reshape(-1,2)
  assert expected.shape==z['xy'].shape
  if count:mx=max(mx,float(np.max(np.abs(expected-z['xy']))))
  for s in (0.,1.):
   b=baseline.predict(x,s,4,.25);f=F.predict(x,s,4,.25)
   assert all(np.array_equal(f[k],b[k])for k in b)
  q=rng.random((64,2))*27;y=rng.random((35,2))*24
  ix,d=match(q,y,2,force=True);j,e=metrics.match_coordinates(q,y,2.)
  assert np.array_equal(ix,j) and np.allclose(d,e)
 assert mx<2e-5
 print('largest toy centroid deviation (px)',mx,flush=True)
 model,device=M.detector(root.parent/'evidence')
 for shape in [(128,128),(89,92)]:
  fixture=rng.normal(size=shape)
  a=M.maps(model,device,[fixture],0.)[0];b=M.maps(model,device,[fixture],1.)[0]
  assert a.shape==b.shape==shape and np.array_equal(a,M.maps(model,device,[fixture],0.)[0])
  q=M.features(fixture,M.locate(a),M.locate(b),a,b)
  assert 0<=q['geometry']<=1
 print('OK',device,'fixtures only',flush=True)
if __name__=='__main__':run()