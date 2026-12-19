from pathlib import Path
import os,sys,csv
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
parser = argparse.ArgumentParser(description="Replay the grouped top-two experiment")
parser.add_argument("dataset", type=Path)
parser.add_argument("cache", type=Path)
args = parser.parse_args()
root, f = args.dataset, args.cache
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import sem_select as sem,numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize
from scipy.special import expit
from functools import lru_cache
d=np.load(f/'development-private.npz')
x=np.concatenate([d['features'],np.load(f/'local-stage.npy')],2)
z=sem.normalized(x)
y=d['identity'];g=d['groups'];ids=d['ids']
truth=(y==0).argmax(1)
rows={r['image_id']:r for r in csv.DictReader(open(root/'data.csv',encoding='utf-8-sig'))}
@lru_cache(None)
def pair(i,a,b):
 r=rows[ids[i]]
 def read(k):
  with Image.open(root/r[k]) as im:return np.array(im)
 raw=read('image').astype(float)
 raw/=max(raw.std(),1e-6)
 m,n=[read('label_'+'ABCD'[j]) for j in (a,b)]
 u,v=np.where(m!=n)
 valid=(u>=6)&(v>=6)&(u<1018)&(v<1530)
 u,v=u[valid],v[valid]
 def metrics(mask):
  stats=[]
  for dy,dx in [(1,0),(0,1)]:
   pts=[]
   for sign in (-1,1):
    yy=u+sign*dy;xx=v+sign*dx
    edge=mask[u,v]!=mask[yy,xx]
    r,c=u[edge],v[edge]
    l,h=yy[edge],xx[edge]
    def continuation(t):
     return (mask[r+t*dx,c+t*dy]==mask[r,c])&(mask[l+t*dx,h+t*dy]==mask[l,h])
    pts.append(np.stack([abs(raw[r-sign*t*dy,c-sign*t*dx]-raw[l+sign*t*dy,h+sign*t*dx]) for t in (0,2,5)]+[continuation(t)&continuation(-t) for t in (1,3,5)]+[(mask[r,c]==4)|(mask[l,h]==4),(mask[r,c]==1)|(mask[l,h]==1)]))
   p=np.hstack(pts)
   stats.extend([np.log1p(p.shape[1]),*(p.sum(1)/(1+p.shape[1]))])
  return np.array(stats)
 return metrics(m)-metrics(n)
def scores(train,test):
 # Same pairwise logistic preference as frozen selector
 t=z[train];h=y[train]==0
 delta=(t[h][:,None,:]-t[~h].reshape(len(t),3,-1)).reshape(-1,t.shape[-1])
 lr=LogisticRegression(C=.03,fit_intercept=False).fit(np.vstack([delta,-delta]),np.repeat([1,0],len(delta)))
 return z[test]@lr.coef_[0]
def split(pool,fold):
 for k in np.unique(fold[pool]):
  test=pool[fold[pool]==k]
  train=pool[~np.isin(g[pool],g[test])]
  yield train,test
def candidates(idx,s):
 a,b=np.argsort(-s,axis=1)[:,:2].T
 gap=np.take_along_axis(s,(a[:,None]),1).ravel()-s[np.arange(len(idx)),b]
 return a,b,gap
def features(idx,a,b):
 return np.stack([pair(i,min(j,k),max(j,k))*(1 if j<k else -1) for i,j,k in zip(idx,a,b)])
for key in ['fold20','fold10']:
 fold=d[key];allidx=np.arange(len(x));records=[]
 for tr,te in split(allidx,fold):
  s=scores(tr,te)
  if key=='fold20':
   expected=np.loadtxt(f/'assign20.csv',delimiter=',')[te]
   assert np.array_equal(s.argmax(1),(expected==0).argmax(1))
  inner=np.zeros_like(y,dtype=float)
  for it,iv in split(tr,fold):inner[iv]=scores(it,iv)
  a,b,gap=candidates(tr,inner[tr])
  ok=(a==truth[tr])|(b==truth[tr])
  X=features(tr,a,b)[ok]
  scale=np.maximum(np.sqrt((X**2).mean(0)),1e-6)
  X=np.clip(X/scale,-3,3)
  label=(truth[tr]==a)[ok]
  def objective(w):
   u=gap[ok]+X@w
   return (np.logaddexp(0,u)-label*u).sum()+5*w@w,X.T@(expit(u)-label)+10*w
  res=minimize(objective,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B')
  assert res.success
  a,b,gap=candidates(te,s)
  adjusted=gap+np.clip(features(te,a,b)/scale,-3,3)@res.x
  pick=np.where(adjusted < -np.log(2),b,a)
  for i,j,k,p,m,t in zip(te,a,b,pick,gap,adjusted):
   status=('kept' if j==truth[i] else 'recovered') if p==truth[i] else ('lost' if j==truth[i] else 'miss')
   records.append([ids[i],fold[i],j,k,p,truth[i],m,t,status])
 from collections import Counter
 print(key, Counter(r[-1] for r in records), "frames", len(records))
