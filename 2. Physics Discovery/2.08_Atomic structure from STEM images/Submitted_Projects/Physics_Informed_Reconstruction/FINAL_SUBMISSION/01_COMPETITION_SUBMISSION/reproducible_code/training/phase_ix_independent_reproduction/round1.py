"""Round 1 on the 800 reused Training samples (F55 rows rebuilt by reuse800.py). Strict within-bank OOF:
for bank b in {0,1}: GroupKFold(3) by reduced formula inside bank b; every model sees only bank-b rows whose
libraries/H3/priors exclude all of bank b. No Validation/Test data; hyperparameters fixed a priori (2209 values).
Models (all scored on Top-10 per sample, pick = argmax score / argmin risk):
  B3top1      B3 rank 1 (the BH3 baseline)
  frozen2209  frozen booster on these rows: IN-SAMPLE (these samples were in its training set) -> reference only
  R_SM        2209 replica: lambdarank, grades from SM distance (0.03/.06/.1/.2/.5, unmatched=0)
  R_CART      same, grades from Cartesian rms Å with the same cut points (unregistered=0)
  RISK        p_reg classifier x rms regressor: risk = p*rms_hat + (1-p)*1 Å (1 Å penalty fixed a priori)
  GAIN        regressor of improvement vs R_SM pick (rms_RSM - rms_cand, registered pairs), switch if predicted >0
              and p_reg>=0.5 (fixed rule). Its base pick comes from the R_SM OOF of the same outer fold.
Outputs 08_training_readiness/round1_*.csv"""
import sys,json,time,joblib
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
S=Path(__file__).resolve().parent;sys.path.insert(0,str(S));import feat55 as F
ROOT=S.parent;T=ROOT.parent;OUT=ROOT/'08_training_readiness'
sys.path.insert(0,str(T/'Chuhui_Integration_Audit/deps'));import lightgbm as lgb
P=dict(objective='lambdarank',metric='ndcg',ndcg_eval_at=[1],learning_rate=.03,num_leaves=15,min_data_in_leaf=30,feature_fraction=.8,
       bagging_fraction=.8,bagging_freq=1,lambda_l2=1.,verbose=-1,label_gain=list(range(6)),num_threads=4,seed=0,deterministic=True,force_row_wise=True)
R=dict(learning_rate=.05,num_leaves=15,min_data_in_leaf=30,feature_fraction=.8,bagging_fraction=.8,bagging_freq=1,lambda_l2=1.,verbose=-1,num_threads=4,seed=0,deterministic=True,force_row_wise=True)
FE=F.FEATURES
def grade(r):r=r.fillna(9);return np.select([r<.03,r<.06,r<.1,r<.2,r<.5],[5,4,3,2,1],0)
def rank(tr,col,n=400):
    tr=tr.sort_values(['sample_id','B3_rank']);return lgb.train(P,lgb.Dataset(tr[FE],grade(tr[col]),group=tr.groupby('sample_id',sort=False).size().values),n)
def reg(tr,y,obj,n=300):return lgb.train(dict(R,objective=obj),lgb.Dataset(tr[FE],y),n)
def load():
    x=pd.concat(pd.read_parquet(p) for p in sorted((ROOT/'04_oof_candidate_cache/reuse800').glob('*.parquet')))
    x=x.rename(columns=lambda c:c[2:] if c.startswith('y_') else c).reset_index(drop=True)
    assert x.groupby('sample_id').size().le(10).all();return x
def pick(x,score,how='max'):
    s=x.assign(s=score).sort_values(['sample_id','s','B3_rank'],ascending=[True,how=='min',True]);return s.groupby('sample_id').head(1).set_index('sample_id')
def metrics(p,n):
    a=p.dropna(subset=['rms'])
    return dict(N=n,registered=len(a),unregistered=n-len(a),strict_hits=int(p.hit.sum()),mean_rms=a.rms.mean(),
                pooled_rms=np.sqrt(np.average(a.rms**2,weights=a.n_atoms_true)),gt1=int((a.rms>1).sum()),mean_raw_a=p.raw_a.mean(),
                sm_matched=int(p.sm.notna().sum()),mean_sm=p.sm.mean(),switched=int((p.B3_rank!=1).sum()))
def main():
    t0=time.time();x=load();n=x.sample_id.nunique();oof=pd.DataFrame(index=x.index);fi=[]
    m0,_=joblib.load(T/'Phase_IX_Precision_Refined_LightGBM/00_frozen_baseline/picker_lgbm.joblib');b0=m0 if isinstance(m0,lgb.Booster) else m0.booster_
    oof['frozen2209']=b0.predict(x[FE],num_threads=4)
    for b in (0,1):
        g=x[x.bank==b]
        for k,(a,c) in enumerate(GroupKFold(3).split(g,groups=g.formula)):
            tr,te=g.iloc[a],g.iloc[c];assert not set(tr.formula)&set(te.formula)
            oof.loc[te.index,'fold']=f'{b}.{k}'
            m=rank(tr,'sm');oof.loc[te.index,'R_SM']=m.predict(te[FE])
            oof.loc[te.index,'R_CART']=rank(tr,'rms').predict(te[FE])
            pc=reg(tr,tr.registered,'binary');rr=tr[tr.registered==1];mr=reg(rr,rr.rms,'regression')
            p=pc.predict(te[FE]);oof.loc[te.index,'p_reg']=p;oof.loc[te.index,'rms_hat']=mr.predict(te[FE])
            # GAIN: base = R_SM pick from an inner OOF over the training part (no peeking at te labels)
            inner=pd.Series(index=tr.index,dtype=float)
            for a2,c2 in GroupKFold(3).split(tr,groups=tr.formula):inner.iloc[c2]=rank(tr.iloc[a2],'sm').predict(tr.iloc[c2][FE])
            bp=pick(tr,inner.values).rms;gtr=tr.assign(base=tr.sample_id.map(bp));gtr=gtr[gtr.registered.eq(1)&gtr.base.notna()]
            oof.loc[te.index,'gain_hat']=reg(gtr,gtr.base-gtr.rms,'regression').predict(te[FE])
            fi.append(pd.Series(m.feature_importance('gain'),FE,name=f'{b}.{k}'))
    x=pd.concat([x,oof],axis=1);x['RISK']=x.p_reg*x.rms_hat+(1-x.p_reg)*1.
    rows=[];picks={}
    picks['B3top1']=pick(x,-x.B3_rank);picks['frozen2209_insample']=pick(x,x.frozen2209)
    for k in ['R_SM','R_CART']:picks[k]=pick(x,x[k])
    picks['RISK']=pick(x,x.RISK,'min')
    base=picks['R_SM'];alt=pick(x[x.p_reg>=.5],x.gain_hat[x.p_reg>=.5]).reindex(base.index)
    sw=alt.gain_hat.gt(0)&alt.candidate_id.ne(base.candidate_id);picks['GAIN']=base.where(~sw,alt)
    o=x.assign(key=x.rms.fillna(np.inf)).sort_values(['sample_id','key']).groupby('sample_id').head(1).set_index('sample_id');o['hit']=x.groupby('sample_id').hit.max();o.loc[o.key==np.inf,'rms']=np.nan
    picks['oracle_top10']=o
    for k,p in picks.items():rows.append(dict(model=k,**metrics(p,n)))
    r=pd.DataFrame(rows);r.to_csv(OUT/'round1_results.csv',index=False)
    # common-set paired comparison against B3top1 (registered in both)
    b3=picks['B3top1'];pr=[]
    for k,p in picks.items():
        c=b3.rms.notna()&p.rms.notna();d=(p.rms-b3.rms)[c]
        pr.append(dict(model=k,common=int(c.sum()),mean_delta=d.mean(),improved=int((d<-1e-9).sum()),worse=int((d>1e-9).sum()),sum_delta=d.sum()))
    pd.DataFrame(pr).to_csv(OUT/'round1_paired_vs_B3.csv',index=False)
    au=dict(p_reg_auc=roc_auc_score(x.registered,x.p_reg),large1_auc=roc_auc_score(x.rms.fillna(9).gt(1),-x.p_reg+x.rms_hat.clip(0,5)))
    x[['sample_id','bank','fold','candidate_id','B3_rank','frozen2209','R_SM','R_CART','p_reg','rms_hat','gain_hat','RISK']].to_parquet(OUT/'round1_oof_scores.parquet',index=False)
    pd.concat(fi,axis=1).mean(1).sort_values(ascending=False).to_csv(OUT/'round1_feature_importance.csv')
    (OUT/'round1_meta.json').write_text(json.dumps(dict(samples=n,rows=len(x),folds='within-bank GroupKFold(3) by formula',lightgbm=lgb.__version__,P=P,R=R,risk_penalty_A=1.,**au,seconds=round(time.time()-t0,1)),indent=1,default=str))
    print(r.round(4).to_string());print(pd.DataFrame(pr).round(4).to_string());print(au)
if __name__=='__main__':main()
