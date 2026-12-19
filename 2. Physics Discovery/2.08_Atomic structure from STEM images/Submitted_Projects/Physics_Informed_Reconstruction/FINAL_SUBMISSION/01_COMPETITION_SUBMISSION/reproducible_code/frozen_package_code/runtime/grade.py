from rank import *
o=Path('05_3d_structure_ranking')
q=pd.read_parquet(D[7]/'training_oof_candidates.parquet');y=pd.read_parquet(D[7]/'training_candidate_labels.parquet')
X=pd.read_parquet('02_feature_engineering/model_features.parquet')
g=pd.read_csv('07_model_evaluation/inner.csv');a=q.sample_id.map(g.set_index('sample_id').inner)
grade=pd.Series(np.select([y.structure_match.eq(1)&y.rmsd_angstrom.lt(.1),y.structure_match.eq(1),y[targets[0]].eq(1)],[3,2,1],0))
s=np.zeros(len(y))
for j in range(3):
 t=a!=j;m=fit('LTR',X[t],grade[t],q.sample_id[t]);s[~t]=score(m,X[~t])
m=fit('LTR',X,grade,q.sample_id);joblib.dump(m,o/'grade.joblib')
x=load_features(pd.read_parquet(A/'validation/validation_candidate_features.parquet'),'validation')
v=score(m,design(x));x.iloc[:,:2].assign(grade_score=v).to_parquet(o/'grade_predictions.parquet')
yy=pd.read_parquet(A/'validation/validation_candidate_labels.parquet')
res=[]
for name,x0,y0,s0 in [('inner',q,y,s),('validation',x,yy,v)]:
 for k in [targets[0],'structure_match']:
  res.append(dict(split=name,target=k,**metrics(x0,y0[k],np.where(x0.c.notna(),s0,-1e6-x0.R5_rank))))
pd.DataFrame(res).to_csv(o/'grade_metrics.csv',index=False)
