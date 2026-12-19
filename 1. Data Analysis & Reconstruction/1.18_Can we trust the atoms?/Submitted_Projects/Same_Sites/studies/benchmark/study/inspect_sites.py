"""Candidate order is fixed before reference evaluation. No training on evaluation arrays."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from core import *
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,map_coordinates
def options(x,a,b,soft):
 p=a['xy'];q=b['xy'];n=len(p)
 links,_=match(p,q,2.)
 keep=np.ones(n,bool);keep[links[:,0]]=False;ix=np.where(keep)[0]
 if not len(ix):return np.empty((0,8))
 d=cKDTree(p).query(p,k=2)[0][:,1]
 unit=float(np.median(d))if n>1 else 1.
 unit=max(unit,1.e-6)
 offset=np.asarray([(i,j)for i in range(-2,3)for j in range(-2,3)if i*i+j*j<=4])
 sub=p[ix]
 def sample(z,q):return map_coordinates(z,q.T[::-1],order=1,mode='nearest')
 residual=sample(soft,(sub[:,None,:]+offset).reshape(-1,2)).reshape(len(ix),-1).max(1)
 dist=np.minimum(cKDTree(q).query(sub)[0]/unit,10)
 lo,hi=np.percentile(x,[1,99]);scaled=(x.astype(float)-lo)/max(1.e-12,hi-lo)
 contrast=sample(np.maximum(gaussian_filter(scaled,1.)-gaussian_filter(scaled,3.),0),sub)
 border=np.minimum(sub,np.array(x.shape[::-1])-1-sub).min(1)
 X=np.column_stack([ix,a['confidence'][ix],a['area'][ix],residual,dist,contrast,np.full(len(ix),unit),border])
 assert np.isfinite(X).all()
 return X
def targets(ids,sm,graph,raw_indices):
 A=(ids[graph]>=0).all(1);B=(sm[graph]>=0).all(1)
 lost=graph[A&~B]
 relevant=lost.ravel()
 return np.isin(raw_indices,ids[relevant][sm[relevant]<0]).astype(int)
def recovered(raw_indices,ra,rb,e):
 available=(ra[e]>=0).all(1)
 before=(rb[e]>=0).all(1)
 selected=np.isin(ra,raw_indices)
 added=selected&(rb<0)
 after=((rb>=0)|added)[e].all(1)
 return int((available&~before&after).sum()),int(added.sum())
def queue_model():
 from sklearn.ensemble import GradientBoostingClassifier
 return GradientBoostingClassifier(n_estimators=60,learning_rate=.06,max_depth=2,min_samples_leaf=30,random_state=118)
def serialize(model,path):
 prior=float(model.init_.class_prior_[1])
 obj={'intercept':np.log(prior/(1-prior)),'rate':model.learning_rate,'trees':[]}
 for est in model.estimators_[:,0]:
  tree=est.tree_
  obj['trees'].append(dict(l=tree.children_left.tolist(),r=tree.children_right.tolist(),feature=tree.feature.tolist(),thr=tree.threshold.tolist(),v=tree.value.ravel().tolist()))
 put(path,obj)
def apply(model,X):
 from scipy.special import expit
 X=X.astype('f4');y=np.full(len(X),model['intercept'],float)
 for tree in model['trees']:
  l,r,f,t,v=[np.asarray(tree[q])for q in ('l','r','feature','thr','v')]
  p=np.zeros(len(y),int)
  for _ in range(3):
   i=np.flatnonzero(l[p]!=-1)
   if not len(i):break
   ix=p[i];p[i]=np.where(X[i,f[ix]]<=t[ix],l[ix],r[ix])
  assert np.all(l[p]==-1)
  y+=model['rate']*v[p]
 return expit(y)
def loadq(ds):
 with np.load(out/ds/'candidates.npz',allow_pickle=False)as f:
  return f['X'],f['ptr']
def fit():
 from sklearn.model_selection import GroupKFold
 rr=records('dev');P=out/'dev'
 X,ptr=loadq('dev')
 Y=[];grp=[];means=[];stats=[]
 with np.load(P/'assignments.npz',allow_pickle=False)as a:
  ids,cuts=a['pairs'],a['offsets']
 for i,r in enumerate(rr):
  e=edges(case(r,'xy'))
  ra,rb=ids[cuts[2*i]:cuts[2*i+1]].T
  sub=X[ptr[i]:ptr[i+1]]
  Y.extend(targets(ra,rb,e,sub[:,0]))
  grp.extend([r['group_id']]*len(sub))
  counts={}
  for name,col in [('peak',1),('center',5),('residual',3)]:
   chosen=sub[np.argsort(-sub[:,col],kind='stable')[:10],0]
   counts[name]=recovered(chosen,ra,rb,e)[0]
  means.append(counts)
 Y=np.array(Y);G=np.array(grp)
 baselines={k:float(np.mean([d[k]for d in means]))for k in ('peak','center','residual')}
 obj=dict(total=len(Y),positive=int(Y.sum()),groups=len(set(G)),baseline=max(baselines,key=baselines.get),means=baselines,
          eligible=bool(Y.sum()>=200 and Y.sum()<len(Y)))
 if not obj['eligible']:
  put(out/'queue-fit.json',obj);print(obj);return
 oof=np.zeros(len(Y))
 for a,b in GroupKFold(n_splits=5).split(X,Y,G):
  assert not set(G[a])&set(G[b])
  fit=queue_model().fit(X[a,1:7],Y[a])
  oof[b]=fit.predict_proba(X[b,1:7])[:,1]
 obj['oof_brier']=float(np.mean((Y-oof)**2))
 model=queue_model().fit(X[:,1:7],Y)
 serialize(model,out/'queue.json')
 assert np.allclose(model.predict_proba(X[:,1:7])[:,1],apply(get(out/'queue.json'),X[:,1:7]),atol=1.e-10)
 obj['sha']=digest(out/'queue.json')
 rng=np.random.default_rng(118)
 shuffled=Y.copy()
 for g in np.unique(G):
  j=np.flatnonzero(G==g);shuffled[j]=rng.permutation(Y[j])
 serialize(queue_model().fit(X[:,1:7],shuffled),out/'shuffled.json')
 obj['null_sha']=digest(out/'shuffled.json');obj['time']=now()
 put(out/'queue-fit.json',obj);print(obj,flush=True)
def select(ds):
 folder=out/ds;info=get(out/'queue-fit.json')
 X,ptr=loadq(ds)
 sc=dict(peak=X[:,1],center=X[:,5],residual=X[:,3],border=-X[:,7])
 if info['eligible']:
  assert digest(out/'queue.json')==info['sha'] and digest(out/'shuffled.json')==info['null_sha']
  sc['learned']=apply(get(out/'queue.json'),X[:,1:7]);sc['reverse']=-sc['learned']
  sc['shuffled']=apply(get(out/'shuffled.json'),X[:,1:7])
 sc['random']=np.random.default_rng(118).random(len(X))
 choices=[]
 for i,r in enumerate(records(ds)):
  first,end=ptr[i:i+2]
  top={key:X[first+np.argsort(-v[first:end],kind='stable')[:20],0].astype(int).tolist()for key,v in sc.items()}
  choices.append(dict(image_id=r['image_id'],candidates=int(end-first),top=top))
 put(folder/'selected.json',choices)
