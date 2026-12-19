import numpy as np
def standard(L,frac):
 L=L.copy();frac=frac.copy()
 if np.linalg.det(L)<0:
  L[:,1]*=-1;frac[:,2]=(-frac[:,2])%1
 assert np.linalg.det(L)>0 and ((frac>=0)&(frac<1)).all()
 return L,frac
