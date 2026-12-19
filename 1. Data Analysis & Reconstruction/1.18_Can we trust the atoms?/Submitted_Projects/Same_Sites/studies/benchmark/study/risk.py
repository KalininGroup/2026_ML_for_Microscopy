"""Calibrate on synthetic development scenes only. No sklearn or pickle object is deserialized."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
import inspect_sites
def regressor():
 from sklearn.ensemble import ExtraTreesRegressor
 return ExtraTreesRegressor(n_estimators=128,max_depth=5,min_samples_leaf=24,max_features=1.,bootstrap=False,random_state=118,n_jobs=1)
def pack(model,cols,dest):
 trees=[t.tree_ for t in model.estimators_];v={}
 for j,tree in enumerate(trees):
  for name in ('children_left','children_right','feature','threshold','value'):v[f'{j}_{name}']=getattr(tree,name).ravel()
 np.savez_compressed(dest,count=np.array(len(trees)),features=np.asarray(cols),**v)
def replay(model,X):
 X=X.astype('f4');pred=np.zeros(len(X))
 with np.load(model,allow_pickle=False)as data:
  count=int(data['count'])
  for j in range(count):
   l,r,feat,threshold,value=[data[f'{j}_{k}']for k in ('children_left','children_right','feature','threshold','value')]
   node=np.zeros(len(X),dtype=int)
   for _ in range(6):
    i=np.where(l[node]>=0)[0]
    if not len(i):break
    z=node[i]
    node[i]=np.where(X[i,feat[z]]<=threshold[z],l[z],r[z])
   assert (l[node]==-1).all()
   pred+=value[node]
 return pred/count
def matrix(data,cols):return np.array([[v[c]for c in cols]for v in data],dtype=float)
def control_scores(v):
 return dict(geometry=-v['unet_geometry'],agreement=v['unet_agreement'],relative=-v['unet_relative_gap'],strength=v['unet_strength'],noise=-v['unet_noise'],map_change=-v['unet_map_change'],weak=v['unet_weak'],starter=v['starter_strength'],constant=1.)
def train():
 from sklearn.model_selection import GroupKFold
 src=out/'dev'
 features=get(src/'features.json')
 rows0=[r for r in get(src/'measurements.json')if r['detector']=='unet']
 assert len(rows0)==len(features)==1152
 assert [z['image_id']for z in rows0]==[z['image_id']for z in features]
 cols=sorted(k for k in features[0]if k.startswith('unet_'))
 X=matrix(features,cols);Y=np.array([v['loss']if v['loss']is not None else np.nan for v in rows0])
 groups=np.asarray([r['group_id']for r in rows0])
 assert np.isfinite(X).all() and len(set(groups))==96
 valid=np.isfinite(Y)
 assert valid.any()
 folds=np.zeros(len(Y),int);predict=np.zeros(len(Y))
 for j,(A,B)in enumerate(GroupKFold(n_splits=5).split(X,groups=groups)):
  assert not set(groups[A])&set(groups[B])
  ix=A[valid[A]]
  fitted=regressor().fit(X[ix],Y[ix])
  folds[B]=j;predict[B]=fitted.predict(X[B])
 controls=[control_scores(v)for v in features]
 cv={key:0 for key in controls[0]}
 for z in range(5):
  ix=np.flatnonzero(folds==z)
  for key in cv:
   chosen=sorted(ix,key=lambda i:(-controls[i][key],rows0[i]['image_id']))[:math.ceil(.75*len(ix))]
   cv[key]+=sum(rows0[i]['usable']for i in chosen)
 positives=(valid&(Y>0));support=dict(eligible=bool(valid.sum()>=200 and positives.sum()>=200 and len(set(groups[positives]))>=15),
                  nonzero=int(positives.sum()),parents=len(set(groups[positives])),cv=cv,control=max(cv,key=cv.get))
 predict[[row['raw_n']<2 for row in rows0]]=1.
 model=regressor().fit(X[valid],Y[valid])
 path=out/'model.npz'
 pack(model,cols,path)
 assert np.allclose(model.predict(X),replay(path,X),rtol=0,atol=1.e-12)
 diag=[dict(image_id=r['image_id'],fold=int(folds[j]),out_of_fold=float(predict[j]),loss=r['loss'])for j,r in enumerate(rows0)]
 table(src/'out_of_fold.csv',diag)
 inspect_sites.fit()
 put(out/'trained.json',dict(queue_sha=digest(out/'queue-fit.json'),support=support,at=now(),sha256=digest(path),lock=digest(root/'lock.json'),n=int(valid.sum()),excluded_no_edges=int(sum(~valid)),
    groups=len(set(groups[valid])),features=cols,seed=118,OOF_MAE=float(np.mean(np.abs(predict[valid]-Y[valid])))))
 print('Model frozen',now(),len(set(groups[valid])),int(valid.sum()),digest(path),flush=True)
def rank(ds):
 folder=out/ds
 trained=get(out/'trained.json')
 assert trained['sha256']==digest(out/'model.npz')
 X=get(folder/'features.json')
 p=replay(out/'model.npz',matrix(X,trained['features']))
 assert np.all((0<=p)&(p<=1))
 order=[]
 for v,t,r in zip(X,p,records(ds),strict=True):
  if round(v['unet_raw_density']*int(r['height'])*int(r['width']))<2:t=1.
  entry=dict(image_id=v['image_id'],risk=float(t),learned=-float(t),geometry=-v['unet_geometry'],agreement=v['unet_agreement'],
     relative=-v['unet_relative_gap'],strength=v['unet_strength'],noise=-v['unet_noise'],map_change=-v['unet_map_change'],
     weak=v['unet_weak'],raw_strength=v['unet_raw_strength'],starter=v['starter_strength'],starter_raw=v['starter_raw_strength'],
     constant=1.)
  order.append(entry)
 assert [r['image_id']for r in order]==[r['image_id']for r in records(ds)]
 put(folder/'ranking.json',order);table(folder/'ranking.csv',order)
 inspect_sites.select(ds)
 put(folder/'seal.json',dict(selected=digest(folder/'selected.json'),at=now(),prediction_sha=digest(folder/'ranking.json'),trained_sha=digest(out/'trained.json'),inference=digest(folder/'inference.json')))
if __name__=='__main__':
 check()
 if sys.argv[1]=='train':train()
 else:
  assert sys.argv[1]=='rank'
  for ds in ('synthetic','experimental','wei','blur'):rank(ds)
