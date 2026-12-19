"""Training-only library helpers. Coordinates and lattice vectors as rows. c is nonperiodic after unwrapping."""
import itertools,hashlib,json,math
from collections import Counter,defaultdict
import numpy as np,pandas as pd
from pathlib import Path
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
def js(x):return json.dumps(x,default=lambda y:y.tolist(),separators=(',',':'),allow_nan=False)
def key(x):return hashlib.sha256(js(x).encode()).hexdigest()[:16]
def csv(rows,p):pd.DataFrame(rows).to_csv(p,index=False)
def layers(z,tol=.05):
 y=np.sort(z);new=np.r_[True,np.diff(y)>tol];idx=np.cumsum(new)-1;return idx[np.argsort(np.argsort(z))],int(new.sum())
def unwrap(z,c):
 z=np.asarray(z)%1;s=np.sort(z);i=np.argmax(np.diff(np.r_[s,s[0]+1]));a=s[(i+1)%len(z)]
 v=(z-a+1e-10)%1-1e-10+a
 center=(v.min()+v.max())/2
 return (v-center)*c,center%1,bool(np.ptp(v)<np.ptp(z)-1e-8)
def get_maps(counts,orbit):
 k=math.gcd(*counts.values());freq=sorted(v//k for v in counts.values())
 # Sort by multiplicity then orbit signature. Keep all permutations among tied signatures.
 sig={e:(n//k,tuple(sorted((r['letter'],r['mult'],r['std_mult']) for r in orbit if r['element']==e))) for e,n in counts.items()}
 groups=[[e for e in sig if sig[e]==t] for t in sorted(set(sig.values()))]
 maps=[]
 for opt in itertools.product(*(itertools.permutations(h) for h in groups)):
  maps.append({e:chr(65+j) for j,e in enumerate(sum(opt,()))})
 return freq,k,maps
def generate(entry,roles=None,pars=None,lattice=None):
 """Regenerate positions from operations and continuous representative parameters."""
 t=entry['transform'];R=np.array(t['R']);b=np.array(t['t']);inv=np.linalg.inv(t['P']);x=np.zeros((entry['N'],3));species=['']*len(x)
 for j,o in enumerate(entry['orbits']):
  z=o['parameters'] if pars is None else pars[j]
  q=np.array(o['anchor'])+np.array(o['basis'])@z;g=o['operations'];w=(R[g]@q+b[g]+o['cell_images']-t['origin'])@inv.T;w[:,2]+=t['center']
  for a,v in zip(o['sites'],w):x[a]=v;species[a]=(roles or entry['elements'])[o['role']]
 x[:,:2]%=1
 return np.array(entry['L'] if lattice is None else lattice),species,x
def distances(x,L):
 delta=x[:,None,:2]-x[None,:,:2];delta-=np.rint(delta)
 shift=np.indices((5,5)).reshape(2,-1).T-2
 return np.linalg.norm((delta[:,:,None]+shift)@L[:2,:2],axis=3).min(2)
def geo(e):
 L,_,x=generate(e);d=distances(x,L);q=d[d>.05];scale=np.sqrt(abs(np.linalg.det(L[:2,:2])))
 z=np.array(e['z_normalized']);a=e['layers'];o=e['overlap'];ls=np.array(e['L'])[:2,:2]
 return dict(d=d/scale,z=z,layer=np.array(a),xy=x[:,:2],L=ls/scale,col=np.array(o),names=e['names'],roles=e['role_alternatives'])
U=np.array(list(itertools.product(range(-2,3),repeat=4))).reshape(-1,2,2);U=U[abs(np.linalg.det(U)).round()==1]
def same(a,b,tol=.06,ztol=.13,metric=.16):
 # A reference angle or base permutation must be compatible with actual lattice and all sites
 L=a['L'];Y=U@b['L'];G=L@L.T
 sel=np.linalg.norm(Y@Y.transpose(0,2,1)-G,axis=(1,2))/np.linalg.norm(G)<metric
 if not sel.any():return False
 ca=a['col'][:,None]==a['col'];cb=b['col'][:,None]==b['col']
 if sorted(ca.sum(1))!=sorted(cb.sum(1)):return False
 v=np.array([a['roles'][0][e] for e in a['names']]);n=len(v)
 for m in b['roles']:
  w=np.array([m[e] for e in b['names']])
  for sign in [1,-1]:
   dz=np.abs(a['z'][:,None]-sign*b['z'])
   level=b['layer'] if sign==1 else b['layer'].max()-b['layer']
   mask=(v[:,None]==w)&(dz<ztol)&(a['layer'][:,None]==level)
   if not mask.any(1).all() or not mask.any(0).all():continue
   for M in U[sel]:
    y=b['xy']@np.linalg.inv(M)
    for j in np.flatnonzero(mask[0]):
     dr=a['xy'][:,None]-y-a['xy'][0]+y[j];dr-=dr.round();err=np.linalg.norm(dr@L,axis=2);r,c=linear_sum_assignment(err+10*(~mask))
     if mask[r,c].all() and err[r,c].max()<tol and np.array_equal(ca,cb[c][:,c]) and abs(a['d']-b['d'][c][:,c]).max()<tol:return True
 return False
