"""Preserve upstream costs. Component decomposition for large arrays only.
The optimizer is additive on disjoint components. Equal cost optima can
differ in identities but not F1. Audit such cases where decomposition is used.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import maximum_bipartite_matching,connected_components
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from atoms_challenge import metrics
dense=metrics.match_coordinates
log=[]
def graph(a,b,r):
 u=cKDTree(a).sparse_distance_matrix(cKDTree(b),r,output_type='coo_matrix')
 # Zero distances are true edges.
 return coo_matrix((np.ones(u.nnz,dtype=np.int8),(u.row,u.col)),shape=u.shape).tocsr()
def match(a,b,r=2.,force=False):
 n,m=len(a),len(b)
 if n*m==0:return dense(a,b,r)
 adj=graph(a,b,r)
 k=int(np.sum(maximum_bipartite_matching(adj,perm_type='column')>=0))
 split=force or n*(n+3*m)>60000000
 ties=0
 if not split:
  idx,dist=dense(a,b,r)
 else:
  co=adj.tocoo()
  big=coo_matrix((co.data,(co.row,co.col+n)),shape=(n+m,n+m))
  _,labels=connected_components(big,directed=False)
  parts={}
  for i,j in zip(co.row,co.col):
   x,y=parts.setdefault(labels[i],(set(),set()))
   x.add(int(i));y.add(int(j))
  res=[]
  for x,y in parts.values():
   if len(x)==len(y)==1:
    res.append((next(iter(x)),next(iter(y))));continue
   ix=np.array(sorted(x)); iy=np.array(sorted(y))
   ii,dd=dense(a[ix],b[iy],r)
   # Check for equal cost alternatives, holding maximum cardinality fixed.
   D=cdist(a[ix],b[iy]);u=len(ix)+1.
   C=np.full((len(ix),len(ix)+len(iy)),u)
   C[:,:len(iy)]=np.where(D<=r,D/r,u**2)
   for i,j in ii:
    old=C[i,j];C[i,j]=u**2
    rr,cc=linear_sum_assignment(C)
    v=cc<len(iy)
    same=v.sum()==len(ii) and np.all(C[rr[v],cc[v]]<=1.) and abs(np.sum(D[rr[v],cc[v]])-dd.sum())<1.e-10
    C[i,j]=old
    if same:ties+=1;break
   res.extend((int(ix[i]),int(iy[j])) for i,j in ii)
  idx=np.array(sorted(res),int).reshape(-1,2)
  dist=np.linalg.norm(a[idx[:,0]]-b[idx[:,1]],axis=1)
 assert len(idx)==k and (dist<=r).all()
 log.append(dict(n=n,m=m,matches=k,split=bool(split),tied_components_if_split=ties))
 return idx,dist
