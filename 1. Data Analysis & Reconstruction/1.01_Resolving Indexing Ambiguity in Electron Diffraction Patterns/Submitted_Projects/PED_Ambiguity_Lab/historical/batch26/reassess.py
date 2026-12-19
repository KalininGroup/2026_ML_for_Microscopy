"""Re-evaluate recovered detections, with unchanged dynamical protocol and separate baseline.
SNR >=20 is an exploratory post-hoc cutoff informed by target/decoy control rates.
The geometry orientation is frozen to fits of previously accepted common spots.
"""
import sys,json,time,os,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from scipy.spatial import cKDTree
sys.path[:0]=['batch24','batch26']
import recover as rec
import dynamical as d
import extend as ext
import evaluate as ev
O=Path('batch26');Z=20
TR=pd.read_csv(O/'target_decoy_trials.csv');F=pd.read_csv(O/'frame_recovery.csv');BASE=pd.read_csv(O/'baseline_intensities.csv')
q=TR[(TR.kind=='target')&(TR.accepted==1)&(TR.matched_SNR>=Z)].copy()
# Distinguish a peak previously rejected at Step04 from an actually new local detection.
frames=pd.read_csv('actual_diagnostic/frames.csv');frames['i']=range(1,665);old=pd.read_csv('actual_diagnostic/step04/refined_spots.csv').merge(frames[['frame','i']],on='frame')
dist=[]
for _,t in q.iterrows():
 p=old[old.i==t.frame][['x_initial_px','y_initial_px','x_refined_px','y_refined_px']].to_numpy().reshape(-1,2);p=p[np.isfinite(p).all(axis=1)]
 dist.append(float(cKDTree(p).query([t.x,t.y])[0]) if len(p) else 999.)
q['prior_detection_distance_px']=dist;q['new_local_detection']=q.prior_detection_distance_px.gt(3).astype(int)
q.to_csv(O/'accepted_recovery.csv',index=False)
ADD=q[q.pilot.eq(0)][['frame','h','k','l','intensity_counts','F2_A','F2_B']].copy()
AUG=pd.concat([BASE,ADD],ignore_index=True)
assert not AUG.duplicated(['frame','h','k','l']).any()
AUG.to_csv(O/'augmented_intensities.csv',index=False)
TARGET=sorted(ADD.frame.unique());NAMES=[x[0] for x in d.MODES]+[x[0] for x in ext.MOD]
for i in TARGET:
 if i not in d.g.profiles:d.g.profiles[i]=rec.make_profile(int(i))
 assert d.g.profiles[i] is not None
def eligible(t):
 h=t[['h','k','l']].to_numpy()
 return len(h)>=8 and len(set(d.g.orbit(v) for v in h))>=5 and np.linalg.matrix_rank(h-h.mean(axis=0))>=2
def verdict(v):
 if len(v)==0:return 'unresolved'
 for k in ['A','B']:
  if (v.train_winner.eq(k)&v.test_winner.eq(k)).all():return k
 return 'unresolved'
def label(z):
 pred=z['pred'];h=z['h'];I=z['intensity'];i=int(z['frame']) if 'frame' in z else None
 return pred,h,I,i
def simulate(i,path):
 r=d.solve(i);np.savez_compressed(path/f'pattern_{i}.npz',h=r['h'],intensity=r['intensity'],pred=r['pred'],counts=json.dumps(r['counts']),flux=r['flux_error'])
 return i
def eval_pred(i,path):
 z=np.load(path/f'pattern_{i}.npz');return [verdict(ev.test(z['h'],z['intensity'],p,i)) for p in z['pred']]
def screen(stage,df):
 path=O/stage;path.mkdir(exist_ok=True);d.D=df;ext.O=path
 todo=[];eligible_ids=[]
 for i in TARGET:
  dd=df[df.frame==i]
  if not eligible(dd):continue
  eligible_ids.append(i)
  if (path/f'pattern_{i}.npz').exists():continue
  if stage=='baseline':
   p=Path('batch25')/f'pattern_{i}.npz'
   if p.exists():
    z=np.load(p)
    if np.array_equal(z['h'],dd[['h','k','l']].to_numpy()) and np.allclose(z['intensity'],dd.intensity_counts.to_numpy()):
     shutil.copyfile(p,path/p.name);continue
  todo.append(i)
 print(stage,'eligible',len(eligible_ids),'new 4-mode simulations',len(todo),flush=True)
 with ProcessPoolExecutor(max_workers=6,initializer=d.precompute if os.name=='nt' else None) as ex:
  for a in as_completed([ex.submit(simulate,i,path) for i in todo]):a.result()
 todo=[]
 for i in eligible_ids:
  k=eval_pred(i,path)
  if len(k)==4 and k[0] in ('A','B') and len(set(k))==1:todo.append(i)
 print(stage,'extensions',len(todo),flush=True)
 with ProcessPoolExecutor(max_workers=6,initializer=d.precompute if os.name=='nt' else None) as ex:
  for a in as_completed([ex.submit(ext.calc,i) for i in todo]):a.result()
 rows=[]
 for i in TARGET:
  rr=dict(frame=i,stage=stage,n=int((df.frame==i).sum()),verdict='not_evaluable',modes=0,full16=0)
  if i in eligible_ids:
   z=np.load(path/f'pattern_{i}.npz');vv=[ev.test(z['h'],z['intensity'],p,i) for p in z['pred']];labels=[verdict(v) for v in vv]
   rr.update(verdict=labels[0] if len(labels)==10 and len(set(labels))==1 and labels[0] in ('A','B') else 'unresolved',modes=len(labels),full16=int(all(len(v)==16 for v in vv)),first4=labels[0] if len(set(labels[:4]))==1 else 'unresolved')
   if len(vv)==10 and len(vv[5]):
    v=vv[5];rr['dense_RMS_A']=float(np.sqrt(v.test_A.mean()));rr['dense_RMS_B']=float(np.sqrt(v.test_B.mean()))
  rows.append(rr)
 return pd.DataFrame(rows)
def main():
 t=time.time();d.precompute()
 b=screen('baseline',BASE);a=screen('augmented',AUG)
 b.to_csv(O/'baseline_results.csv',index=False);a.to_csv(O/'augmented_results.csv',index=False)
 z=b.merge(a,on='frame',suffixes=('_baseline','_augmented')).merge(F[['frame','group','pilot']],on='frame')
 z['new_preference']=((z.verdict_augmented.isin(['A','B']))&~z.verdict_baseline.isin(['A','B'])).astype(int)
 z['new_evaluable']=((z.verdict_baseline=='not_evaluable')&(z.verdict_augmented!='not_evaluable')).astype(int)
 z['new_vs_step25']=z.verdict_augmented.isin(['A','B']).astype(int) # all were unresolved in Step25
 z.to_csv(O/'reassessment.csv',index=False)
 print(z[z.verdict_augmented.isin(['A','B'])].to_string(index=False),flush=True)
 print('seconds',time.time()-t,flush=True)
if __name__=='__main__':main()
