from pathlib import Path
import numpy as np,pandas as pd,sys,gzip,json,itertools,hashlib
from scipy.optimize import linear_sum_assignment
from functools import lru_cache
sys.path.insert(0,'.')
from paths import H,R
with open(R/'element_properties_complete.csv') as f:
 import csv
 Z={r['element']:int(float(r['Z'])) for r in csv.DictReader(f)}
root=Path('10_ML2_candidate_pool')
U=np.array(list(itertools.product(range(-2,3),repeat=4))).reshape(-1,2,2);U=U[np.abs(np.linalg.det(U)).round()==1]
@lru_cache(512)
def basis(L,T):
 L=np.array(L).reshape(2,2);T=np.array(T).reshape(2,2)
 B=U@L;err=np.linalg.norm(B@B.transpose(0,2,1)-T@T.T,axis=(1,2))/np.linalg.norm(T@T.T)
 out=[]
 for j in np.where(err<.045)[0]:
  a,_,b=np.linalg.svd(B[j].T@T);out.append((j,np.linalg.inv(U[j]),B[j]@a@b))
 return abs(np.linalg.norm(B[err.argmin(),0])-np.linalg.norm(T[0])),out
def align(T,x,z,E,L,y,w,F,ops):
 # common image representatives linked to reference cell. no rescaling
 if sorted(E)!=sorted(F) or not ops:return None
 mask=np.array(E)[:,None]!=F;anchor=mask.sum(1).argmax();best=None
 for j,inv,B in ops:
  Y=y@inv;d=x[:,None]-Y
  for b in np.where(~mask[anchor])[0]:
   dd=d-d[anchor,b];cart=x[:,None]@(T-B)+(dd-dd.round())@B
   cart-=cart[anchor,b].copy();xy=(cart*cart).sum(2)
   for sign in [1,-1]:
    dz=z[:,None]-sign*w;cost=xy+(dz-dz[anchor,b])**2;cost[mask]=1e12
    ii,jj=linear_sum_assignment(cost);r=cart[ii,jj];r-=r.mean(0);u=dz[ii,jj];u-=u.mean()
    e=(r*r).sum(1);err=e+u*u;key=(float(err.mean()),float(err.max()))
    if best is None or key<best[0]:
     order=sign*w[jj];order-=order.mean()
     flip=bool(np.any(((z[:,None]-z)>.12)&((order[:,None]-order)<-.12)))
     best=(key,np.sqrt(e.mean()),np.sqrt((u*u).mean()),int(j),sign,jj.tolist(),flip)
 return best
def score(t,truth):
 x=np.array(truth['frac']);T=np.array(truth['L_A'])[:2,:2];c=np.linalg.norm(truth['L_A'][2]);L=np.array(t['L'])
 z=x[:,2]%1;s=np.sort(z);gap=np.diff(np.r_[s,s[0]+1]);z=((z-s[(gap.argmax()+1)%len(z)]+1e-9)%1)*c
 a0=abs(np.linalg.norm(L[0])-np.linalg.norm(T[0]));a,ops=basis(tuple(L.flatten()),tuple(T.flatten()))
 ret=dict(raw_a=a0,eq_a=a,lattice=int(bool(ops)),matched=0,hit=0,comparable=0)
 if not t['valid']:return ret
 w=np.array(t['z'],float);ce=abs(t['c']-c);ret.update(ce=ce,he=abs(np.ptp(w)-np.ptp(z)),ve=abs(t['c']-np.ptp(w)-gap.max()*c))
 if not ops:return ret
 ans=align(T,x[:,:2],z,truth['Z'],L,np.array(t['xy']),w,[Z[k] for k in t['elements']],ops)
 if ans:
  (sq,mx),xy,dz,j,sign,p,flip=ans;r=sq**.5
  comp=ce<.05*c;match=comp and mx<=.25**2+1e-12
  ret.update(rms=r,xy=xy,dz=dz,op=j,sign=sign,permutation=json.dumps(p),inverted=flip,max_site=mx**.5,comparable=int(comp),matched=int(match),hit=int(match and r<.1))
 return ret
def controls():
 t=dict(L=[[3,0],[.5,4]],elements=['C','C','O'],xy=[[.1,.3],[.4,.2],[.8,.9]],z=[-1,0,1],c=17,valid=True)
 q=dict(frac=np.c_[t['xy'],.5+np.array(t['z'])/17],Z=[6,6,8],L_A=[[3,0,0],[.5,4,0],[0,0,17]])
 Y=np.array(t['xy']);L=np.array(t['L']);A=np.array([[1,1],[0,1]])
 cases={'identity':t,'shift':dict(t,xy=(Y+.43)%1,z=[3,4,5]),'basis':dict(t,L=A@L,xy=Y@np.linalg.inv(A)),'reflection':dict(t,z=[1,0,-1]),'reorder':dict(t,xy=Y[[1,0,2]],z=[0,-1,1]),'distort':dict(t,L=L*1.01),'vacuum':dict(t,c=18),'element':dict(t,elements=['C','C','C']),'single':dict(t,z=[-1,0,1.3])}
 a=pd.DataFrame({k:score(v,q) for k,v in cases.items()}).T;a.to_csv(root/'controls.csv')
 assert a.rms.iloc[:5].max()<1e-7 and a.loc['distort','rms']>.001 and not a.loc['vacuum','matched'] and not a.loc['element','matched'] and not a.loc['single','hit']
def main(split):
 controls();o=root/split;src=o/'pool.jsonl.gz';assert (o/'index.parquet').exists()
 (o/'frozen.sha256').write_text(hashlib.sha256(src.read_bytes()).hexdigest())
 refs={r['sid']:r for r in (json.loads(s)['raw'] for s in open(next(H.glob('02*/structures/'+('validation' if split=='val' else 'train')+'.jsonl'))))}
 rows=[]
 for n,(i,ts) in enumerate(itertools.groupby(map(json.loads,gzip.open(src)),lambda r:r['sample_id'])):
  for t in ts:rows.append(dict(sample_id=i,uid=t['uid'],**score(t,refs[i])))
  if n%50==0:print(n,flush=True)
 d=pd.DataFrame(rows);d.to_parquet(o/'cartesian_labels.parquet',index=False)
 a=d[d.comparable==1];assert np.allclose(a.rms**2,a.xy**2+a.dz**2)
 print(len(d),d.groupby('sample_id').hit.max().sum())
if __name__=='__main__':main(sys.argv[1])
