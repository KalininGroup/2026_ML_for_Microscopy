"""Dynamic PED search across ALL 175 conditional intensity-geometry profiles.
Stage 1: four previously fixed scenarios for each pattern, regardless of PCA score.
Stage 2: all remaining six scenarios for stage-1 survivors.
A pattern must have the SAME A/B preference in every valid train/test split in all ten scenarios.
Reuse prior Step24 42 unchanged caches. No final HKL promotions or independent ground truth.
"""
from pathlib import Path
import os,sys,shutil,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
sys.path[:0]=['batch24']
import dynamical as d
import extend as ext
import evaluate as ev
O=Path('batch25');O.mkdir(exist_ok=True)
ext.O=O
NAMES=[v[0] for v in d.MODES]+[v[0] for v in ext.MOD]
FR=pd.read_csv('batch23/frame_results.csv');VR=pd.read_csv('batch23/heldout_intensity_check.csv')
DA=d.D
SELECT=sorted(map(int,DA.frame.unique()))
assert len(SELECT)==175 and set(SELECT)==set(FR[FR.status=='conditional'].frame)
OLD_META=json.loads(Path('batch24/simulation_metadata.json').read_text());OLD=set(OLD_META['patterns'])
def stage1calc(i):
 r=d.solve(i)
 np.savez_compressed(O/f'pattern_{i}.npz',h=r['h'],intensity=r['intensity'],pred=r['pred'],counts=json.dumps(r['counts']),flux=r['flux_error'])
 return i,r['flux_error']
def verdict(v):
 if len(v)==0:return 'unresolved'
 for k in ('A','B'):
  if (v.train_winner.eq(k)&v.test_winner.eq(k)).all():return k
 return 'unresolved'
def first_stage():
 records=[]
 for i in SELECT:
  z=np.load(O/f'pattern_{i}.npz');h=z['h'];I=z['intensity'];pred=z['pred']
  labels=[verdict(ev.test(h,I,pred[j],i)) for j in range(4)]
  win=labels[0] if labels[0] in ('A','B') and len(set(labels))==1 else 'unresolved'
  records.append(dict(frame=i,stage1=win,**dict(zip(NAMES[:4],labels))))
 f=pd.DataFrame(records);f.to_csv(O/'stage1.csv',index=False)
 return f
def run():
 t=time.time();pre=d.precompute();tests=d.tests()
 for i in OLD:
  src=Path('batch24')/f'pattern_{i}.npz';dst=O/src.name
  if not dst.exists():shutil.copyfile(src,dst)
 todo=[i for i in SELECT if not (O/f'pattern_{i}.npz').exists()]
 print('Stage 1: new simulations',len(todo),'reused',len(SELECT)-len(todo),flush=True)
 with ProcessPoolExecutor(max_workers=6,initializer=d.precompute if os.name=='nt' else None) as ex:
  fut={ex.submit(stage1calc,i):i for i in todo}
  for j,a in enumerate(as_completed(fut),1):
   i,err=a.result()
   if j%15==0 or j==len(todo):print('stage 1',j,'/',len(todo),'seconds',round(time.time()-t,1),flush=True)
 f=first_stage();survivors=f[f.stage1.isin(['A','B'])].frame.astype(int).tolist();print('Stage 1 stable',len(survivors),'new outside Step24',len(set(survivors)-OLD),flush=True)
 todo=[]
 for i in survivors:
  z=np.load(O/f'pattern_{i}.npz')
  if z['pred'].shape[0]==4:todo.append(i)
 print('Stage 2: new six-scenario extensions',len(todo),flush=True)
 with ProcessPoolExecutor(max_workers=6,initializer=d.precompute if os.name=='nt' else None) as ex:
  fut={ex.submit(ext.calc,i):i for i in todo}
  for j,a in enumerate(as_completed(fut),1):
   i,err=a.result()
   if j%4==0 or j==len(todo):print('stage 2',j,'/',len(todo),'seconds',round(time.time()-t,1),flush=True)
 (O/'simulation_metadata.json').write_text(json.dumps(dict(patterns=SELECT,prior_cached=sorted(OLD),modes=[list(v) for v in d.MODES]+[list(v) for v in ext.MOD],THICK_nm=d.THICK.tolist(),assumed_voltage_V=d.VOLT,tests=tests,structure_tests=pre,elapsed_s=time.time()-t,initial_pass=survivors,max_flux_error=float(max(float(np.load(O/f'pattern_{i}.npz')['flux']) for i in SELECT)),policy='All four modes on every pattern; all six extra modes on every initial survivor. Prior 42 already ten-mode simulated. Failing any mode logically precludes ten-mode rule.'),indent=2))
def summarize():
 rows=[];details=[]
 prev=FR.merge(VR[['frame','all_train_test_same','tests','heldout_log_RMS_A','heldout_log_RMS_B']],on='frame',how='left').set_index('frame')
 old_strict=set(json.loads(Path('batch24/summary.json').read_text())['all_modes_retain_frames'])
 for i in SELECT:
  z=np.load(O/f'pattern_{i}.npz');P=z['pred'];h=z['h'];I=z['intensity'];p=prev.loc[i]
  row=dict(frame=i,prior_candidate=int(p.prior_candidate),prior_pca_score_B=float(p.PCA_hybrid_pB),prior_pca_preference=p.PCA_hybrid_stable95,prior_kinematic_split=p.all_train_test_same,prior_step24_evaluated=int(i in OLD),prior_step24_robust=int(i in old_strict),measured_reflections=len(h),simulated_modes=len(P))
  labels=[]
  for j in range(len(P)):
   mode=NAMES[j];v=ev.test(h,I,P[j],i);s=verdict(v);labels.append(s)
   row[mode+'_verdict']=s;row[mode+'_n_tests']=len(v)
   for b in ('A','B'):
    row[mode+'_RMS_'+b]=float(np.sqrt(v['test_'+b].mean()))
    row[mode+'_median_thick_'+b]=float(v['thick_'+b].median())
   v.insert(0,'mode',mode);v.insert(0,'frame',i);details.append(v)
  first=labels[0] if labels[0] in ('A','B') and len(set(labels[:4]))==1 else 'unresolved'
  final=labels[0] if len(labels)==10 and labels[0] in ('A','B') and len(set(labels))==1 else 'unresolved'
  row['stage1_preference']=first;row['dynamic_robust_preference']=final
  row['new_vs_step24']=int(final in ('A','B') and i not in old_strict)
  row['outside_step24_shortlist']=int(final in ('A','B') and i not in OLD)
  row['new_vs_pca_preliminary']=int(final in ('A','B') and p.PCA_hybrid_stable95 not in ('A','B'))
  row['pca_conflict']=int(final in ('A','B') and p.PCA_hybrid_stable95 in ('A','B') and final!=p.PCA_hybrid_stable95)
  row['new_vs_kinematic_split']=int(final in ('A','B') and p.all_train_test_same not in ('A','B'))
  if len(P)==10:
   L=ev.log_templates(P[4:6]);L=L-L.mean(axis=-1,keepdims=True);row['expanded_dense_log_rms']=float(np.sqrt(np.mean((L[0]-L[1])**2)))
  rows.append(row)
 df=pd.DataFrame(rows);df.to_csv(O/'frame_results.csv',index=False);pd.concat(details).to_csv(O/'heldout_predictions.csv',index=False)
 # All 664 in audit, explicitly distinguish branch-evaluable vs excluded.
 allf=FR[['frame','prior_candidate','status']].merge(df[['frame','stage1_preference','dynamic_robust_preference','simulated_modes']],on='frame',how='left')
 allf.to_csv(O/'all_664_audit.csv',index=False)
 S=df[df.dynamic_robust_preference.isin(['A','B'])];new=S[S.outside_step24_shortlist==1];c=S[S.prior_candidate==1];newc=new[new.prior_candidate==1]
 # Dense/expanded convergence; no proof of complete basis convergence.
 k=np.select([S.dynamic_robust_preference=='A',S.dynamic_robust_preference=='B'],[S.dense_1deg_RMS_A,S.dense_1deg_RMS_B],default=np.nan)
 ss=dict(TIFF_total=664,hybrid_evaluable=len(df),prior_candidates_evaluable=int(df.prior_candidate.sum()),prior_ambiguous_set=155,stage1_all=len(df),stage1_preferred=int(df.stage1_preference.isin(['A','B']).sum()),stage1_preferred_original=int((df.stage1_preference.isin(['A','B'])&df.prior_candidate.eq(1)).sum()),ten_modes_completed=int(df.simulated_modes.eq(10).sum()),dynamic_robust_all=len(S),dynamic_robust_original=len(c),A_B=S.dynamic_robust_preference.value_counts().to_dict(),A_B_original=c.dynamic_robust_preference.value_counts().to_dict(),prior_step24_retained=int(S.prior_step24_robust.sum()),new_vs_step24=int(S.new_vs_step24.sum()),new_vs_step24_original=int(c.new_vs_step24.sum()),new_outside_shortlist=len(new),new_outside_shortlist_original=len(newc),new_outside_shortlist_frames=new.frame.tolist(),new_outside_shortlist_original_frames=newc.frame.tolist(),new_vs_PCA_preliminary=int(S.new_vs_pca_preliminary.sum()),new_vs_PCA_preliminary_original=int(c.new_vs_pca_preliminary.sum()),PCA_conflicts=int(S.pca_conflict.sum()),PCA_conflicts_original=int(c.pca_conflict.sum()),new_vs_kinematic_split=int(S.new_vs_kinematic_split.sum()),new_vs_kinematic_split_original=int(c.new_vs_kinematic_split.sum()),robust_full16=int(S.dense_1deg_n_tests.eq(16).sum()),original_robust_full16=int(c.dense_1deg_n_tests.eq(16).sum()),median_expanded_dense_log_rms=float(S.expanded_dense_log_rms.median()),median_dense_heldout_winner_log_RMS=float(np.median(k)),certified=0,new_HKL=0,warning='Conditional internal evidence, all experimental labels unknown. No claim of actual indexing accuracy. Finite-beam elastic model; no detector/absorption correction; thickness profiled on training groups; shared data across splits.')
 (O/'summary.json').write_text(json.dumps(ss,indent=2));print(json.dumps(ss,indent=2),flush=True)
 return df,ss
if __name__=='__main__':
 run();summarize()
