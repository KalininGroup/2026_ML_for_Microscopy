from controls import *
from scipy.optimize import linear_sum_assignment
from itertools import product
U=np.array(list(product(range(-2,3),repeat=4))).reshape(-1,2,2);det=abs(np.linalg.det(U)).round();V=U[det==1];H=U[(det>=2)&(det<=6)]
def params(L):
 a,b=norm(L);return np.array([a,b,np.degrees(np.arccos(np.clip(L[0]@L[1]/(a*b),-1,1)))])
def error(L,T,mat):
 Y=mat@L;return np.linalg.norm(Y@Y.transpose(0,2,1)-T@T.T,axis=(1,2))/np.linalg.norm(T@T.T)
def match(x,y,T):
 if not len(x) or not len(y):return np.array([]),[],[],np.zeros(2)
 diff=x[:,None]-y;t=diff.reshape(-1,2)
 dis=norm(wrap(diff[None]-t[:,None,None])@T)
 candidates=np.argsort(-np.sum(dis.min(-1)<.23,axis=1),kind='stable')[:12];best=None
 for j in candidates:
  p=t[j]
  for _ in range(2):
   d=wrap(diff-p);e=norm(d@T);a,b=linear_sum_assignment(np.minimum(e,.42));hit=e[a,b]<.25
   if hit.any():p=p+d[a[hit],b[hit]].mean(0)
  e=norm(wrap(diff[a,b]-p)@T);key=(-(e<=.1).sum(),-(e<=.2).sum(),np.minimum(e,.42).sum())
  if best is None or key<best[0]:best=key,e,a,b,p
 return best[1:]
def evaluate(e,T,x):
 L=np.array(json.loads(e.L));y=np.array(json.loads(e.uv)).reshape(-1,2);err=error(L,T,V);idx=err.argmin();mae=abs(params(V[idx]@L)-params(T));raw=abs(params(L)-params(T));cand=V[err<.045]
 out=dict(true_M=len(x),count=int(len(y)==len(x)),lattice=int(len(cand)>0),gram=err.min(),a=mae[0],b=mae[1],gamma=mae[2],raw_a=raw[0],raw_b=raw[1],raw_gamma=raw[2],strict=0,geometry=0,projected=0,MAE=np.nan,RMSD=np.nan,perms=[],pairs=[],aligned=[])
 best=None
 for A in cand:
  w=y@np.linalg.inv(A);d,i,j,p=match(x,w,T)
  if len(y)==len(x) and len(d) and d.max()<=.125:
   out['perms'].append(j.tolist());out['geometry']=out['projected']=1
   if np.array_equal(A,np.eye(2)):out['strict']=1
  key=(-(d<=.1).sum(),-(d<=.2).sum(),d.sum())
  if best is None or key<best[0]:best=key,d,i,j,w+p
 if not len(cand) and len(y):
  for A in H[error(L,T,H)<.045]:
   if round(abs(np.linalg.det(A)))*len(y)!=len(x):continue
   reps=np.unique(np.rint((np.array(list(product(range(6),repeat=2)))@np.linalg.inv(A))*60).astype(int)%60,axis=0)/60
   w=(y@np.linalg.inv(A)+reps[:,None]).reshape(-1,2)
   if match(x,w,T)[0].max()<=.125:out['projected']=1;break
  for A in H[error(T,L,H)<.045]:
   if round(abs(np.linalg.det(A)))*len(x)!=len(y):continue
   reps=np.unique(np.rint((np.array(list(product(range(6),repeat=2)))@np.linalg.inv(A))*60).astype(int)%60,axis=0)/60
   w=(x@np.linalg.inv(A)+reps[:,None]).reshape(-1,2)
   if match(y,w,L)[0].max()<=.125:out['projected']=1;break
 d=np.array([])
 if best:
  _,d,i,j,w=best;keep=d<=.2
  if keep.any():out.update(MAE=d[keep].mean(),RMSD=rms(d[keep]),pairs=list(zip(i[keep],j[keep])),aligned=w%1)
 for k in [5,10,20]:
  n=int((d<=k/100).sum());out.update({f'tp{k}':n,f'P{k}':n/max(1,len(y)),f'R{k}':n/len(x),f'F{k}':2*n/(len(x)+len(y))})
 for k in ['pairs','perms','aligned']:out[k]=js(out[k])
 return out
if __name__=='__main__':
 a=pd.read_csv('controls.csv')
 if 'blind' in sys.argv:a=pd.concat([a,pd.read_csv('blind.csv')],ignore_index=True)
 tr=json.load(open(B/'lattice_translation_operations.json'));c=pd.read_csv(D/'atomic_column_scattering.csv').query('tol_A==0.05').groupby('id');s=pd.read_csv('training50.csv').set_index('sid')
 a=a.join(pd.DataFrame([evaluate(e,np.array(tr[e.sid]['metric']['L']),c.get_group(s.id[e.sid])[['u','v']].values) for e in a.itertuples()]))
 a['failure']=(a.Mhat==0)|~np.isfinite(a.RMSE)
 a.to_csv('geometry_reconstruction_predictions.csv',index=False)
 b=a[a['rank']==1].groupby(['exp','method']);m=b.mean(numeric_only=True);m['n']=b.size();m['n_localized']=b.MAE.count();m.to_csv('geometry_reconstruction_metrics.csv');print(m[['count','geometry','projected','F10','MAE','RMSE']].round(3))
