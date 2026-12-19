import numpy as np
from physics import E
from itertools import product
sh=np.array(list(product([-1,0,1],repeat=2)))
def contact(x,z,L,r):
 d=x[:,None]-x;d-=np.rint(d);D=np.hypot(np.linalg.norm((d[:,:,None]+sh)@L,axis=-1),np.abs(z[:,None,None]-z[None,:,None]))
 D[D<1e-7]=100
 R=D/(r[:,None,None]+r[None,:,None]);return R.min((1,2)),(R<1.25).sum((1,2))
def complete(t,el,x,L,store,refine=True):
 e=t['e'];r=np.array([E[a][1] for a in el]);h=t['h']*np.clip(r.mean()/t['radius'],.65,1.45)
 zn=np.array(e['z_normalized']);best=None;base=None
 for a in ([1,.9,1.1,.8,1.2] if refine and h>1e-6 else [1]):
  z=zn*h*a;rat,cn=contact(x,z,L,r);bond=np.mean(np.minimum(6,abs(rat-store['contact'])/.18))+np.maximum(.7-rat,0).sum()*5
  coord=np.mean(abs(cn-store['cn']))/4;score=bond+.25*coord+1.5*abs(a-1)
  if base is None:base=[bond,coord]
  if best is None or score<best[0]:best=score,a,bond,coord
 _,a,bond,coord=best
 return dict(h0=h,c15=h+15,h=h*a,c=h*a+t['gap'],z=zn*h*a,bond=bond,coord=coord,base=base,mirror=e['hmirror'])
