from paths import *
sys.path.insert(0,'xgb2')
import pandas as pd,numpy as np,time,joblib
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier,XGBRanker
cols='rmse initial_rmse a b gamma area period_index area_ratio layer_group orbit_count dxy dz frequency atoms columns max_overlap k mean_Z radius EN h c gap layers image periodicity k_cost prototype_cost metric area_cost bond coordination complexity scatter rmse_delta rmse_rank bond_rank prototype_cost_rank'.split()
extra={'density':'candidate atoms / area','sym':'|a-b|/(a+b)','relative_area':'area / group median','n_elements':'distinct input symbols','image_path':'generation path I','proto_path':'path C','n_paths':'distinct generation routes at lattice index','cell_support':'fraction of query at lattice index','period_delta':'periodicity above query minimum','scattering_rank':'within-query scatter cost rank','n_same_counts':'number with same period index, k and projected column count (not projection equivalence)','overlap_fraction':'1-columns/atoms','rel_rmse':'RMSE rank fraction','density_delta':'absolute difference from group median density','rmse_ratio':'RMSE / floor-limited best RMSE','pre_gain':'initial RMSE minus optimized RMSE'}
import json
from pathlib import Path
from enrich import info
extra.update(info)
extra.update(physical_percentile='Frozen R5 rank / group size',r5delta='R5 minus per-query minimum',mirror_flag='source mirror flag',plane_code='fixed plane group code in schema',wyckoff_rank='descending fold frequency rank')
planes='p1 p2 pm pg cm pmm pmg pgg cmm p4 p4m p4g p3 p3m1 p31m p6 p6m'.split()
def load_features(x,split):
 p=Path('02_feature_engineering')/(split+'.parquet')
 return x.merge(pd.read_parquet(p),on=['sample_id','candidate_id'],how='left',validate='1:1')

features=cols+list(extra)
def design(x):
 x=x.copy();g=x.groupby('sample_id');l=x.groupby(['sample_id','period_index'])
 x['density']=x.atoms/x.area;x['sym']=abs(x.a-x.b)/(x.a+x.b);x['relative_area']=x.area/g.area.transform('median')
 x['n_elements']=x.formula.str.count('[A-Z]');x['image_path']=x.generation_path.eq('I');x['proto_path']=x.generation_path.eq('C')
 x['n_paths']=l.generation_path.transform('nunique');x['cell_support']=l.area.transform('size')/g.area.transform('size')
 x['period_delta']=x.periodicity-g.periodicity.transform('min');x['scattering_rank']=g.scatter.rank()
 x['n_same_counts']=x.groupby(['sample_id','period_index','k','columns']).area.transform('size')
 x['overlap_fraction']=1-x['columns']/x.atoms;x['rel_rmse']=g.rmse.rank(pct=True);x['density_delta']=abs(x.density-g.density.transform('median'))
 x['rmse_ratio']=x.rmse/g.rmse.transform('min').clip(lower=.01);x['pre_gain']=x.initial_rmse-x.rmse
 x['physical_percentile']=x.R5_rank/g.area.transform('size');x['r5delta']=x.R5-g.R5.transform('min')
 x['seed_area']=x.area/x.area_ratio;x['mirror_flag']=pd.to_numeric(x.mirror,errors='coerce')
 x['plane_code']=x.plane.map({k:i for i,k in enumerate(planes)})
 x['wyckoff_rank']=g.wp_freq.rank(ascending=False)
 return x[features].astype('float32').replace([np.inf,-np.inf],np.nan)
def learner(key):
 kw=dict(n_estimators=36,min_samples_leaf=3,random_state=76,n_jobs=2)
 xkw=dict(n_estimators=55,max_depth=4,learning_rate=.09,n_jobs=2,random_state=76,tree_method='hist')
 m={'LR':LogisticRegression(max_iter=500,C=.3,solver='liblinear'),'RF':RandomForestClassifier(**kw),'ET':ExtraTreesClassifier(**kw),'HG':HistGradientBoostingClassifier(max_iter=50,max_leaf_nodes=12,early_stopping=False,random_state=76),'XGB':XGBClassifier(**xkw),'LTR':XGBRanker(objective='rank:ndcg',**xkw)}[key]
 return make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),StandardScaler(),m)
def fit(key,X,y,q):
 m=learner(key);size=q.value_counts(sort=False).to_numpy();assert q.nunique()==(q!=q.shift()).sum()
 if key=='LTR':m.fit(X,y,xgbranker__group=size)
 else:m.fit(X,y,**{m.steps[-1][0]+'__sample_weight':len(y)/len(size)/np.repeat(size,size)})
 return m
def score(m,X):return m.predict_proba(X)[:,1] if hasattr(m,'predict_proba') else m.predict(X)
def metrics(x,y,s):
 k=pd.DataFrame(dict(i=x.sample_id,cid=x.candidate_id,t=y,s=s)).sort_values(['i','s','cid'],ascending=[True,False,True])
 k['rank']=k.groupby('i').cumcount()+1;k['dcg']=k.t/np.log2(k['rank']+1)
 g=k.groupby('i');a=g['t'].sum();first=k[k.t==1].groupby('i')['rank'].min().reindex(a.index,fill_value=np.inf)
 ideal=np.r_[0,np.cumsum(1/np.log2(2+np.arange(int(a.max()))))]
 return dict(N=len(a),**{'top'+str(z):(first<=z).mean() for z in [1,3,5,10]},mrr=(1/first).mean(),ndcg=(g.dcg.sum()/np.maximum(1,ideal[a.to_numpy(int)])).mean(),oracle=(a>0).mean())
targets=['element_assignment_correct_extended','element_assignment_correct','layer_group_correct','wyckoff_prototype_correct','geometric_prototype_correct','structure_match']
def run(debug=False):
 base=D[7];out=Path('07_model_evaluation')
 if debug:base=base/'debug';out=base
 x=pd.read_parquet(base/'training_oof_candidates.parquet');y=pd.read_parquet(base/'training_candidate_labels.parquet')
 assert x.iloc[:,:2].equals(y.iloc[:,:2]) and x.sample_id.nunique()==len(pd.read_csv(base/'training_query_groups.csv'))
 x=load_features(x,"train");assert x.mae.notna().all()
 X=design(x);X.to_parquet("02_feature_engineering/model_features.parquet",index=False);assert not X.isin([np.inf,-np.inf]).any().any()
 groups=x[['sample_id','formula']].drop_duplicates();splits=[]
 for j,(a,b) in enumerate(GroupKFold(3).split(groups,groups=groups.formula)):
  assert not set(groups.iloc[a].formula)&set(groups.iloc[b].formula)
  groups.loc[groups.index[b],'inner']=j;splits.append((x.sample_id.isin(groups.iloc[a].sample_id),x.sample_id.isin(groups.iloc[b].sample_id)))
 groups.to_csv(out/'inner.csv',index=False);record=[];pred=x.iloc[:,:2].copy();config={}
 for t in targets[:1 if debug else 6]:
  yy=y[t];best=(-1,None)
  for key in ['R5','LR','RF','ET','HG','XGB','LTR']:
   st=time.time();s=-x.R5_rank.to_numpy() if key=='R5' else np.zeros(len(x))
   if key!='R5':
    for a,b in splits:
     m=fit(key,X[a],yy[a],x.sample_id[a]);s[b]=score(m,X[b])
   stat=metrics(x,yy,s);pred[t+'_'+key]=s;record.append(dict(target=t,model=key,seconds=time.time()-st,**stat))
   if key!='R5' and stat['top1']>best[0]:best=(stat['top1'],key)
   print(t,key,round(stat['top1'],4),round(stat['oracle'],4),flush=True)
   pd.DataFrame(record).to_csv(out/'training_metrics.csv',index=False)
  config[t]=best[1]
  if not debug:
   m=fit(best[1],X,yy,x.sample_id);joblib.dump(m,out/(t+'.joblib'),compress=3)
  pred.to_parquet(out/'inner_predictions.parquet',index=False)
 (out/'selection.json').write_text(json.dumps(config,indent=2))
if __name__=='__main__':run(False)
