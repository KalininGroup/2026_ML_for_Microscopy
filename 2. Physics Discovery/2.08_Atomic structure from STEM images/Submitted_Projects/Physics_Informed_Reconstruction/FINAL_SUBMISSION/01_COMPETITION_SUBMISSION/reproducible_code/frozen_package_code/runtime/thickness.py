from rank import *
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor
import re
out=Path('06_thickness_regression');lib=json.load(open(R/'lib.json'));pr=pd.read_csv(R/'element_properties_complete.csv').set_index('element')
def elements(q):return [s for e,n in re.findall(r'([A-Z][a-z]?)(\d+)',q) for s in [e]*int(n)]
def row(el,L,wp,n,layer,orb):
 p=pr.loc[el];a,b=np.linalg.norm(L,axis=1)
 return dict(wp=wp,r=p.covalent_A.mean(),rmin=p.covalent_A.min(),rmax=p.covalent_A.max(),Z=p.Z.mean(),en=p.Electronegativity.mean(),area=abs(np.linalg.det(L)),small=min(a,b),large=max(a,b),layers=n,group=layer,orbit=orb)
def true(a):
 return row(a['names'],np.array(a['L'])[:2,:2],a['L2'],a['nlayers'],a['layer'],len(a['orbits']))
def pred(a):
 return row(elements(a.formula),np.array([[a.a,0],[a.b*np.cos(np.radians(a.gamma)),a.b*np.sin(np.radians(a.gamma))]]),a.wp,a.layers,a.layer_group,a.orbit_count)
def run():
 fold=pd.read_csv(D[7]/'fold_assignments.csv');ids=fold.loc[fold.fold!=0,'sample_id']
 xs=pd.DataFrame([true(lib[str(i)]) for i in ids]);ys=pd.DataFrame([{k:lib[str(i)][k] for k in ['h','v','c']} for i in ids])
 table=pd.concat([xs,ys],axis=1).groupby('wp').median();med=ys.median();columns=xs.columns.drop('wp').tolist()
 def transform(x):
  X=x[columns].copy()
  return np.column_stack([X.to_numpy(float),x.wp.to_numpy()[:,None]==table.index.to_numpy()])
  return X.to_numpy(float)
 X=transform(xs);models={}
 for k,reg in [('RF',RandomForestRegressor(n_estimators=75,random_state=34,min_samples_leaf=2)),('ET',ExtraTreesRegressor(n_estimators=75,random_state=34,min_samples_leaf=2)),('XGB',MultiOutputRegressor(XGBRegressor(n_estimators=80,n_jobs=2,max_depth=4,random_state=34)))]:
  models[k]=make_pipeline(SimpleImputer(strategy='median'),reg).fit(X,ys)
 joblib.dump((models,columns,table,med),out/'thickness_regressor.joblib',compress=3)
 stats=[]
 for name,fx,fy in [('pilot',base/'training_oof_candidates.parquet',None),('validation',A/'validation/validation_candidate_features.parquet',next(H.glob('02*/structures/validation.jsonl')))]:
  x=pd.read_parquet(fx).query('B3_rank==1').set_index('sample_id');ids=x.index
  xx=pd.DataFrame([pred(r) for r in x.itertuples()]);cases={'B3':xx}
  if name=='pilot':
   cases['oracle_geometry']=pd.DataFrame([true(lib[str(i)]) for i in ids])
   y=np.array([[lib[str(i)][k] for k in ['h','v','c']] for i in ids])
  else:
   truth={}
   for line in open(fy):
    a=json.loads(line)['raw'];z=np.sort(np.array(a['frac'])[:,2]%1);c=np.linalg.norm(a['L_A'][2]);v=np.diff(np.r_[z,z[0]+1]).max()*c;truth[a['sid']]=[c-v,v,c]
   y=np.array([truth[i] for i in ids])
  for mode,x0 in cases.items():
   m=table.reindex(x0.wp).reset_index(drop=True);u=m[ys.columns].fillna(med).to_numpy();s=u.copy();s[:,0]*=(x0.r/m.r).fillna(1);s[:,2]=s[:,0]+s[:,1]
   results={'global':np.tile(med,(len(x0),1)),'prototype':u,'radius':s,**{k:v.predict(transform(x0)) for k,v in models.items()}}
   for key,p in results.items():
    err=np.mean(abs(p-y),axis=0);stats.append([name,mode,key,len(ids),*err,np.mean(abs(p[:,0]+p[:,1]-y[:,2]))])
    pd.DataFrame(dict(sample_id=ids,h=p[:,0],v=p[:,1],direct_c=p[:,2],sum_c=p[:,0]+p[:,1])).to_csv(out/f'{name}_{mode}_{key}.csv',index=False)
 pd.DataFrame(stats,columns='set inputs model n h_MAE v_MAE direct_c_MAE sum_c_MAE'.split()).to_csv(out/'thickness_results.csv',index=False)
if __name__=='__main__':
 base=D[7];run()
