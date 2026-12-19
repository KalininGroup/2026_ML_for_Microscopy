import numpy as np
from source.jarvis_core import STEMConv
from types import FunctionType
import forward_model_jarvis as j
class Fixed(STEMConv):
 def superpose_deltas(self,positions,array):
  b=np.floor(positions).astype(int);u=positions-b
  for i,h in [(0,0),(1,0),(0,1),(1,1)]:
   np.add.at(array[0],((b[:,0]+i)%array.shape[1],(b[:,1]+h)%array.shape[2]),(1-abs(i-u[:,0]))*(1-abs(h-u[:,1])))
  return array
f=j.render_A
render_B=FunctionType(f.__code__,dict(f.__globals__,STEMConv=Fixed),'render_B',f.__defaults__)
def W(Y,Z,p=1.8,collapsed=True):
 return ((np.asarray(Y)>0) if collapsed else np.array(Y))@np.asarray(Z)**p
def rerank(pool,z,y,p=1.8):
 y=y/np.sum(y);out=[]
 for _,k,b in pool:
  v=W(b,z,p);loss=np.mean(((v/v.sum()-y)/max(y))**2)
  out.append((float(loss),k,b))
 return sorted(out,key=lambda t:t[:2])
