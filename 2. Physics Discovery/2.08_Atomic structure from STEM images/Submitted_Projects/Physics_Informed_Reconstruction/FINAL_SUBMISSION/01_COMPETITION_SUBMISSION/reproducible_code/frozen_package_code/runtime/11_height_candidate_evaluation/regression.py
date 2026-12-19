import sys
sys.path[:0]=['.','10_ML2_candidate_pool','12_multi_objective_ranking','11_height_candidate_evaluation']
from audit import *
from cartesian import score as measure
def X(k):
 a=get(k);return a[a.isB].set_index('sample_id')
def fit_reg():
 x=pd.concat([X('train'),X('more')]);y=np.array([[lib[str(i)][k] for k in ['h','v']] for i in x.index])
 def new():return ExtraTreesRegressor(n_estimators=100,min_samples_leaf=2,random_state=52)
 q='a b gamma area layers h gap orbit_count frequency dxy dz mean_Z radius EN radius_span Z_max Z_min columns k max_overlap n_elements mixed density layer_group z_spread'.split()
 xx=x[q].fillna(-1);out=y*0
 for tr,te in GroupKFold(3).split(xx,groups=x.formula):
  assert not set(x.formula.iloc[tr])&set(x.formula.iloc[te])
  out[te]=new().fit(xx.iloc[tr],y[tr]).predict(xx.iloc[te])
 print('internal',np.abs(out-y).mean(0))
 m=new().fit(xx,y);joblib.dump((q,m),dst/'oof_regressor.joblib',compress=2)
 v=X('val');p=pd.DataFrame(m.predict(v[q].fillna(-1)),index=v.index,columns=['h','v'])
 with gzip.open(dst/'oof_hv.jsonl.gz','wt') as w:
  for t in map(json.loads,gzip.open(root/'val/pool.jsonl.gz')):
   if not t['uid'].endswith('_B3'):continue
   h,g=p.loc[t['sample_id']];z=np.array(t['z']);h=h if np.ptp(z)>1e-8 else 0
   t.update(z=(z*h/max(np.ptp(z),1.e-8)).tolist(),c=h+g,h=h,uid=t['uid']+'_oof');t['valid']=hashes(t)!=None
   w.write(json.dumps(t)+'\n')
 refs={a['sid']:a for a in (json.loads(t)['raw'] for t in open(next(H.glob('02*/structures/validation.jsonl'))))}
 y=pd.DataFrame([dict(sample_id=t['sample_id'],**measure(t,refs[t['sample_id']])) for t in map(json.loads,gzip.open(dst/'oof_hv.jsonl.gz'))]).set_index('sample_id')
 b=get('val','targets');b=b[b.uid.str.endswith('_B3')].set_index('sample_id');y['change']=y.hit-b.hit
 print(y.hit.sum(),y.matched.sum(),y.he.mean(),y.ve.mean(),y.ce.mean(),y.change.value_counts())
 y.to_csv(dst/'oof_regression_scores.csv')
if __name__=='__main__':fit_reg()
