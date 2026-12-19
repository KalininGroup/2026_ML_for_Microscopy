import numpy as np, itertools
from abtem.parametrizations import PengParametrization
P=PengParametrization()
def lam(kV):
    V=kV*1e3; return 12.2643/np.sqrt(V*(1+0.978476e-6*V))
def gam(kV): return 1+kV*1e3/510998.95
def f(el,s): return float(P.scattering_factor(el)(np.array([s]))[0])  # k = sin(theta)/lambda (checked: C f_e(0.2)~1.3 A)
fcc=[(0,0,0),(.5,.5,0),(.5,0,.5),(0,.5,.5)]
dia=fcc+[tuple(v+.25 for v in p) for p in fcc]
def xi(basis,a,hkl,kV,B=0.0):
    s=np.linalg.norm(hkl)/(2*a)
    F=abs(sum(f(el,s)*np.exp(-B*s*s)*np.exp(2j*np.pi*np.dot(hkl,p)) for el,p in basis))
    return np.pi*a**3/(lam(kV)*gam(kV)*F)/10, F
au=[('Au',p) for p in fcc]; si=[('Si',p) for p in dia]
sto=[('Sr',(0,0,0)),('Ti',(.5,.5,.5)),('O',(.5,.5,0)),('O',(.5,0,.5)),('O',(0,.5,.5))]
for nm,b,a,hkl in (('au',au,4.078,(1,1,1)),('au',au,4.078,(2,0,0)),('au',au,4.078,(2,2,0)),('si',si,5.431,(1,1,1)),('si',si,5.431,(2,2,0)),('si',si,5.431,(4,0,0)),('sto',sto,3.905,(1,0,0)),('sto',sto,3.905,(1,1,0))):
    x1,F1=xi(b,a,hkl,100,0.0); x2,F2=xi(b,a,hkl,200,0.0)
    print(nm,hkl,'ref F %.2f xi100 %.1f xi200 %.1f nm'%(F2,x1,x2))
