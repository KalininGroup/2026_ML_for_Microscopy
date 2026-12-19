"""Inversion API has no identifier, target count, element labels or true weights for relative experiments."""
import numpy as np,itertools,math
from functools import lru_cache
@lru_cache(3000)
def vectors(t,cap):
 return np.array([x for x in itertools.product(*(range(min(i,cap)+1) for i in t)) if 0<sum(x)<=cap],int)
def search(v,Z,y,limit=12,cap=5,width=40,p=1.7,absolute=False):
 # Each step retains feasible partial assignments only. Last column uses exact residual.
 m=len(y);n=sum(v);out=[];w=Z**p
 for k in range(max(1,math.ceil(max(2,m)/n)),min(limit,m*cap)//n+1):
  t=np.array(v)*k;C=vectors(tuple(t),cap);unit=1 if absolute else t@w
  target=y if absolute else y/y.sum()
  loss=((C@w/unit-target[:,None])/max(target.max(),1e-10))**2
  rem=t[None,:];S=np.zeros(1);path=np.empty((1,0),int)
  for a in range(m-1):
   R=rem[:,None,:]-C;u=R.sum(2);valid=(R.min(2)>=0)&(u>=m-a-1)&(u<=(m-a-1)*cap)
   i,j=np.nonzero(valid);val=S[i]+loss[a,j]
   if len(i)>width:
    pick=np.argpartition(val,width-1)[:width];i,j,val=i[pick],j[pick],val[pick]
   rem=R[i,j];S=val;path=np.column_stack((path[i],j))
  S=S+((rem@w/unit-target[-1])/max(target.max(),1e-10))**2
  Y=np.concatenate([C[path],rem[:,None,:]],axis=1)
  out.extend((float(round(s/m,14)),k,b) for s,b in zip(S,Y))
 return sorted(out,key=lambda a:(a[0],a[1]))
def affine(v,Z,y):
 # Profile the nonnegative slope for each discrete candidate, signed intercept
 pool={}
 for b in [0,.5*y.min(),.95*y.min(),-.1*y.max()]:
  for _,k,Y in search(v,Z,y-b):
   u=Y@(Z**1.7);a=u-u.mean();A=max(1e-12,float(a@(y-y.mean())/max(a@a,1e-15)))
   B=y.mean()-A*u.mean();val=np.mean((y-A*u-B)**2)
   pool[Y.tobytes()]=(round(float(val),14),k,Y)
 return sorted(pool.values(),key=lambda a:(a[0],a[1]))
def certify(v,Z,y,absolute=False,limit=12,cap=5):
 # Exact noiseless feasibility at every k: enumerate each local match and enforce conservation.
 m=len(y);n=sum(v);sol=[]
 for k in range(1,limit//n+1):
  t=np.array(v)*k
  if sum(t)<max(2,m) or sum(t)>m*cap:continue
  C=vectors(tuple(t),cap);w=Z**1.7;u=C@w/(1 if absolute else t@w)
  a=y if absolute else y/y.sum()
  choices=[C[abs(u-x)<1e-10] for x in a]
  if all(map(len,choices)):
   for Y in itertools.product(*choices):
    if np.array_equal(np.sum(Y,0),t):sol.append((k,np.array(Y)))
 return sol
