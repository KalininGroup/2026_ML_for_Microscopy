from rank import *
out=Path('07_model_evaluation');base=D[7]
def fusion(x,s):
 q=x.sample_id;v=pd.Series(np.array(s),index=x.index)
 hi=v.groupby(q).transform('max');lo=v.groupby(q).transform('min')
 norm=(v-lo)/(hi-lo).clip(lower=1e-7);phys=np.exp(-(x.R5-x.R5.groupby(q).transform('min'))/2)
 scores={'R-ML0':-x.R5_rank,'R-ML1':v,'R-ML3':v.where((phys>.1)&x.c.notna(),-1e6-x.R5_rank)}
 for a in [.25,.5,.75]:scores['R-ML2_'+str(a)]=a*norm+(1-a)*phys
 isb=x.B3_rank.eq(1);first=isb|(~isb.groupby(q).transform('any')&x.R5_rank.eq(1))
 vc=v.where(x.c.notna(),-1e8);adv=(vc.groupby(q).transform('max')-vc.where(first).groupby(q).transform('max'))/(hi-lo).clip(lower=1e-7)
 for margin in [0,.1,.25,.5,.75,1.01]:scores['R-ML4_'+str(margin)]=vc.where(adv>margin,first.astype(float))
 return scores
def top(x,s):return pd.Series(np.asarray(s)).groupby(x.sample_id).idxmax()
def train_fusion():
 x=pd.read_parquet(base/'training_oof_candidates.parquet');y=pd.read_parquet(base/'training_candidate_labels.parquet')
 pred=pd.read_parquet(out/'inner_predictions.parquet');cfg=json.load(open(out/'selection.json'));t=targets[0]
 assert x.iloc[:,:2].equals(pred.iloc[:,:2])
 results=[];b=top(x,-x.B3_rank.fillna(1e6));ref=y[t].loc[b].values
 for k,s in fusion(x,pred[t+'_'+cfg[t]]).items():
  j=top(x,s);p=y[t].loc[j].values;results.append(dict(method=k,changes=int((b!=j).sum()),gain=int((p>ref).sum()),loss=int((p<ref).sum()),accuracy=p.mean()))
 f=pd.DataFrame(results);f.to_csv(out/'fusion_internal.csv',index=False)
 cfg['fusion']=f.sort_values(['accuracy','changes'],ascending=[False,True]).iloc[0].method
 cfg['hashes']={p.name:sha(p) for p in out.glob('*.joblib')};cfg['features']=features
 (out/'frozen.json').write_text(json.dumps(cfg,indent=2));return cfg
def infer(x,cfg):
 start=time.time();X=design(x);times={'design':time.time()-start};s={}
 for t in targets:
  m=joblib.load(out/(t+'.joblib'));start=time.time();s[t]=score(m,X);times[t]=time.time()-start
 r=fusion(x,s[targets[0]]);r.update({'B3':-x.B3_rank.fillna(1e8+x.R5_rank),'R5':-x.R5_rank,'ML-A':s[targets[0]],'ML-B':s[targets[3]],'ML-C':np.where(x.c.notna(),s[targets[5]],-1e6-x.R5_rank),'ML-original':s[targets[1]],'ML-layer':s[targets[2]],'ML-geo':s[targets[4]],'Fusion':r[cfg['fusion']]})
 return r,times
def evaluate():
 cfg=train_fusion();z=A/'validation'
 x=load_features(pd.read_parquet(z/'validation_candidate_features.parquet'),'validation');assert x.mae.notna().all()
 scores,times=infer(x,cfg);pd.concat([x.iloc[:,:2],pd.DataFrame(scores)],axis=1).to_parquet(out/'validation_scores.parquet',index=False)
 (out/'inference_seconds.json').write_text(json.dumps(times))
 y=pd.read_parquet(z/'validation_candidate_labels.parquet');assert x.iloc[:,:2].equals(y.iloc[:,:2])
 b=pd.read_csv(R/'baseline_audit.csv').set_index('sid').sort_index();stats=[];detail=[];rankings=[]
 y['under01']=y.rmsd_angstrom.lt(.1)&y.structure_match.eq(1)
 for key,s in scores.items():
  j=top(x,s);p=y.loc[j].set_index('sample_id').sort_index().copy()
  use=(x.loc[j].set_index('sample_id').B3_rank==1) if key.startswith('R-ML4') or (key=='Fusion' and cfg['fusion'].startswith('R-ML4')) or key=='B3' else pd.Series(False,index=b.index)
  for col,k in [('structure_match','crystal'),('under01','under01'),('lattice_c_error','c15_err'),('rmsd_angstrom','rms')]:
   p.loc[use,col]=b.loc[use,k].astype(p[col].dtype)
  p['version_B3']=use;p['model']=key;p['weak']=b.weak;p['subperiod']=b.extra;p['low']=b.low
  p['change']=p[targets[0]]-b.element;p['delta3d']=p.structure_match-b.crystal
  detail.append(p.reset_index());cols0=['lattice_correct',*targets,'under01','lattice_a_error','lattice_c_error']
  stats.append(dict(model=key,**p[cols0].mean().to_dict(),n_c=p.lattice_c_error.count(),gain=(p.change>0).sum(),loss=(p.change<0).sum(),gain3d=(p.delta3d>0).sum(),loss3d=(p.delta3d<0).sum()))
  if key in ['ML-A','ML-B','ML-C','ML-layer','ML-geo','ML-original','R5','R-ML2_0.5']:
   for t in targets:rankings.append(dict(model=key,target=t,**metrics(x,y[t],s)))
 d=pd.concat(detail);d.to_csv(out/'paired_validation.csv',index=False);d[(d.change!=0)|(d.structure_match==0)|(d.low==1)].to_csv(out/'exceptions.csv',index=False)
 pd.DataFrame(rankings).to_csv(out/'rank_metrics.csv',index=False)
 pd.DataFrame(stats).to_csv(out/'validation_metrics.csv',index=False)
 pd.concat([d.loc[d[k]==1].groupby('model')[targets].mean().assign(group=k) for k in ['weak','subperiod','low']]).to_csv(out/'subgroups.csv')
 print(cfg['fusion']);print(pd.DataFrame(stats).iloc[-9:][['model',targets[0],'structure_match','gain','loss']])
if __name__=='__main__':evaluate()
