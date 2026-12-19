"""Train the LightGBM picker on honest training candidates; evaluate with grouped CV on training
(by formula fold) and on validation. Test is NOT touched here.
usage: picker_train.py"""
import sys,numpy as np,pandas as pd,lightgbm as lgb,joblib
O='/home/chenchuhuihu/hackthon/bench/out/'
tr=pd.read_parquet(O+'pick_train.parquet');va=pd.read_parquet(O+'pick_val.parquet')
def prep(d):
 d=d.sort_values(['id','B3_rank']).copy();g=d.groupby('id')
 for k in ['fwd_nrmse','fit_rmse','B3_score','R5','image_term','h','p_sig_el','p_sig_col','cnt_sig_col']:
  d[k+'_d1']=d[k]-g[k].transform('first');d[k+'_dmin']=d[k]-g[k].transform('min')
 d['rank_in']=d.B3_rank
 # relevance grade from official rms (unmatched = 0)
 r=d.rms.fillna(9);d['rel']=np.select([r<.03,r<.06,r<.1,r<.2,r<.5],[5,4,3,2,1],0)
 return d
tr,va=prep(tr),prep(va)
DROP={'id','fold','candidate_id','rms','rel'}
F=[c for c in tr.columns if c not in DROP]
P=dict(objective='lambdarank',metric='ndcg',ndcg_eval_at=[1],learning_rate=.03,num_leaves=15,min_data_in_leaf=30,
 feature_fraction=.8,bagging_fraction=.8,bagging_freq=1,lambda_l2=1.,verbose=-1,label_gain=list(range(6)),num_threads=32,seed=0)
def fit(d,n=400):
 return lgb.train(P,lgb.Dataset(d[F],d.rel,group=d.groupby('id',sort=False).size().values),n)
def score(d,s,K=10,margin=0.):
 d=d.assign(s=s);d=d[d.B3_rank<=K];out=[]
 for i,x in d.groupby('id',sort=False):
  r1=x.iloc[0];b=x.loc[x.s.idxmax()]
  out.append(b if b.s>r1.s+margin else r1)
 s=pd.DataFrame(out);m=s.rms.notna()
 return dict(matched=int(m.sum()),official=round(s.rms[m].mean(),4),under01=int((s.rms<.1).sum()),changed=int((s.B3_rank!=1).sum()),N=len(s))
def base(d):return score(d,-d.B3_rank.values)
if __name__=='__main__':
 print('features:',len(F))
 # 1) honest check on training: train on 2 folds, predict the 3rd
 oof=np.zeros(len(tr))
 for f in range(3):
  m=fit(tr[tr.fold!=f]);oof[(tr.fold==f).values]=m.predict(tr.loc[tr.fold==f,F])
 print('TRAIN (cross-fold)  baseline:',base(tr))
 for K in [3,5,10]:print(f'  picker top{K}:',score(tr,oof,K))
 # 2) final model on all training candidates -> validation
 m=fit(tr);sv=m.predict(va[F]);joblib.dump((m,F),O+'picker_lgbm.joblib')
 print('VALIDATION baseline:',base(va))
 for K in [3,5,10]:
  for mg in [0,.5,1.]:print(f'  picker top{K} margin{mg}:',score(va,sv,K,mg))
 imp=pd.Series(m.feature_importance('gain'),F).sort_values(ascending=False);print('top features:',(imp/imp.sum()).head(12).round(3).to_dict())
