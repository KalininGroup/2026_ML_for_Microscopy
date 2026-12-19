import numpy as np,itertools
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import spglib
shift=np.array(list(itertools.product(range(-2,3),repeat=2)))
def distance(x,y,L):
 d=(x[:,None]-y[None,:]+.5)%1-.5
 return np.sqrt((((d[:,:,None]+shift)@L)**2).sum(3).min(2))
def geometry(uv,L):
 x=np.array(uv);L=np.array(L);m=len(x);d=distance(x,x,L)
 # periodic Voronoi proxy: first shell out to 1.22 times local NN, include nonzero self images
 ds=np.linalg.norm((x[:,None,None]-x[None,:,None]+shift)@L,axis=3)
 ds[ds<1e-6]=np.inf;near=ds.min((1,2));adj=(ds<=1.22*near[:,None,None]).sum(2)
 lattice=np.eye(3);lattice[:2,:2]=L;lattice[2,2]=30
 perms={tuple(range(m))}
 try:
  s=spglib.get_symmetry((lattice,np.c_[x,np.zeros(m)],np.ones(m,int)),symprec=.005)
  if s:
   for rot,tr in zip(s['rotations'],s['translations']):
    if rot[2,2]!=1:continue
    u=x@rot[:2,:2].T+tr[:2];q=((u[:,None]-x[None]+.5)%1-.5)@L
    z=np.linalg.norm(q,axis=2);j=z.argmin(1)
    if len(set(j))==m and z.min(1).max()<.005:perms.add(tuple(j))
 except (RuntimeError,ValueError):pass
 return d,near,adj,np.array(sorted(perms))
