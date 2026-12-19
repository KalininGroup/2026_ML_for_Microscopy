import sys
sys.path[:0]=['.','10_ML2_candidate_pool']
from frames import *
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from scipy.special import expit
dest=Path('12_multi_objective_ranking')
def get(s,k='frame'):return pd.read_parquet(root/s/(k+'.parquet'))
def build(x,l):
 X=x[F].astype('float32').fillna(-999);w=1/x.groupby('sample_id').uid.transform('size');w/=w.mean()
 clf=ExtraTreesClassifier(n_estimators=42,random_state=111,min_samples_leaf=3,max_features=.4,n_jobs=2).fit(X,l[ts],sample_weight=w)
 a=l.comparable.eq(1);reg=ExtraTreesRegressor(n_estimators=40,random_state=21,min_samples_leaf=3,n_jobs=2).fit(X[a],np.log1p(10*l.loc[a,['rms','xy','dz']]),sample_weight=w[a])
 grades=np.select([l.hit.eq(1)&l.rms.lt(.05),l.hit.eq(1),l.matched.eq(1),a&l.rms.lt(.3)],[5,4,2,1],0)
 m=XGBRanker(objective='rank:ndcg',n_estimators=48,max_depth=4,learning_rate=.08,tree_method='hist',n_jobs=2,random_state=24)
 m.fit(X,grades,group=x.groupby('sample_id',sort=False).size().values)
 return clf,reg,m
def apply(models,x):
 clf,reg,m=models;X=x[F].astype('float32').fillna(-999)
 r=pd.DataFrame({k:a[:,1] for k,a in zip(ts,clf.predict_proba(X))},index=x.index)
 r[['total','inplane','normal']]=np.expm1(reg.predict(X))/10;r['grade']=m.predict(X)
 return r
def scores(x,r):
 H=r.hit;T=r.matched;P=r[ts[3:6]].mean(axis=1);L=r[ts[:3]].mean(axis=1)
 G=expit(r.grade);W=np.exp(-x.min_cost/2);D=np.exp(-r.total/.15)
 o=pd.DataFrame(dict(B3=x.isB.astype(float),binary=H,continuous=D,inplane=np.exp(-r.inplane/.08),normal=np.exp(-r.normal/.08),M7=.60*H+.12*T+.12*D+.08*P+.08*L,M8A=(H+.10*T+.08*D)*(.35+.65*L),M8B=(H+.1*T+.1*L)*(.5+.5*P),M10=G))
 o['M9']=.6*o.M7+.2*G+.2*W
 for v in [.05,.15,.3]:o['M11_'+str(v)]=o.M9+x.isB*v
 return o
def best(x,s):return s.groupby(x.sample_id,sort=False).idxmax().to_numpy()
def train(n):
 o=dest/str(n);o.mkdir(exist_ok=True)
 xx=[];ll=[]
 for s in (['train'] if n==200 else ['train','more']):
  a=get(s);y=get(s,'targets');keep=a.valid
  xx.append(a[keep]);ll.append(y[keep])
 x=pd.concat(xx,ignore_index=True);l=pd.concat(ll,ignore_index=True);g=x[['sample_id','formula']].drop_duplicates()
 assert len(g)==n and x.sample_id.nunique()==n and x.sample_id.ne(x.sample_id.shift()).sum()==n
 vv=[]
 for j,(tr,te) in enumerate(GroupKFold(3).split(g,groups=g.formula)):
  assert not set(g.iloc[tr].formula)&set(g.iloc[te].formula)
  t=x.sample_id.isin(g.iloc[tr].sample_id);v=apply(build(x[t],l[t]),x[~t]);v['fold']=j;vv.append(v);print(j,flush=True)
 r=pd.concat(vv).sort_index();r.to_parquet(o/'raw_oof.parquet')
 # OOF isotonic calibration for deployment. Selection uses uncalibrated discrimination scores only.
 cal={k:IsotonicRegression(out_of_bounds='clip').fit(r[k],l[k]) for k in ts}
 z=scores(x,r);a=[]
 for key in z:
  ix=best(x,z[key]);y=l.loc[ix];a.append([key,y.hit.sum(),y.matched.sum(),y.ce.mean(),y.eq_a.mean(),y[ts[2]].mean()])
 df=pd.DataFrame(a,columns='method hits matched c_mae a_mae element'.split()).sort_values(['hits','matched','c_mae'],ascending=[False,False,True]);print(df)
 df.to_csv(o/'inner_metrics.csv',index=False);key=df[df.method!='B3'].iloc[0].method
 dec,config=decision(x,z,key,r,l,o)
 bundle=(build(x,l),cal,key,dec,config);joblib.dump(bundle,o/'frozen.joblib',compress=2)
 (o/'freeze.json').write_text(json.dumps(dict(features=F,method=key,selection=config,sha256=sha(o/'frozen.joblib')),indent=1))
 predict(n)
def meta(x,z,key,r):
 b=best(x,z.B3);j=best(x,z[key]);v=x.loc[j].reset_index(drop=True);u=x.loc[b].reset_index(drop=True)
 second=z[key].where(~x.structure_hash.eq(x.sample_id.map(dict(zip(v.sample_id,v.structure_hash)))),-1)
 idx=best(x,second)
 agree=np.mean([x.loc[best(x,z[k])].structure_hash.values==v.structure_hash.values for k in ['binary','M10','M7','M9']],axis=0)
 m=pd.DataFrame(dict(margin=z[key].values[j]-second.values[idx],agreement=agree,phys=v.R5-u.R5,lattice=v.B3_lattice,proto=v.B3_proto,projection=v.projection_hash.eq(u.projection_hash),image=v.rmse-u.rmse,prior=v.frequency,vertical=abs(v.h-u.h),gain=r.hit.values[j]-r.hit.values[b],complete=v.valid))
 return m.astype(float),b,j
def decision(x,z,key,r,l,o):
 m,b,j=meta(x,z,key,r);delta=l.hit.values[j]-l.hit.values[b];target=delta>0
 dec=make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(C=.1,random_state=12)).fit(m,target) if len(np.unique(target))>1 else None
 a=[]
 for v in [0,.005,.02,.05,.10,.2]:
  mask=m.margin.values>=v;a.append([v,int((mask&(b!=j)).sum()),int((delta[mask]>0).sum()),int((delta[mask]<0).sum()),int(delta[mask].sum())])
 f=pd.DataFrame(a,columns='threshold changes gain loss net'.split());f.to_csv(o/'thresholds.csv',index=False)
 m.assign(sample_id=x.sample_id.values[b],delta=delta).to_csv(o/'pair_training.csv',index=False)
 return dec,dict(threshold=float(f.sort_values(['net','changes'],ascending=[False,True]).iloc[0].threshold),base_rate=float(target.mean()))
def infer(x,bundle):
 models,cal,key,dec,config=bundle;r=apply(models,x);z=scores(x,r);m,b,j=meta(x,z,key,r)
 for k in ts:r['cal_'+k]=cal[k].predict(r[k])
 z['C0']=z.B3;z['C1']=z[key]
 conf=dec.predict_proba(m)[:,1] if dec is not None else np.zeros(len(j))
 for k,cond in [('C2',m.margin>=config['threshold']),('C3',m.agreement>=.75),('C4',conf>max(config['base_rate'],.15))]:z[k]=np.isin(x.index,np.where(cond,j,b)).astype(float)
 return r,z,m.assign(sample_id=x.sample_id.values[b],raw_replace_score=conf)
def predict(n):
 o=dest/str(n);bundle=joblib.load(o/'frozen.joblib');x=get('val');x=x[x.valid].reset_index(drop=True)
 t=time.perf_counter();r,z,m=infer(x,bundle);print('seconds',time.perf_counter()-t,flush=True)
 m.to_csv(o/'confidence.csv',index=False)
 pd.concat([x[['sample_id','uid']],z,r.add_prefix('out_')],axis=1).to_parquet(o/'ranked.parquet',index=False)
if __name__=='__main__':train(int(sys.argv[1]))
