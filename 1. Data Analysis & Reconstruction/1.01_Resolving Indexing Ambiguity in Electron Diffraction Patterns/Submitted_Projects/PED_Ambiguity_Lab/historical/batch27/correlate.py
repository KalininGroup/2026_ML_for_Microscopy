"""Cross-pattern empirical intensity consensus using measured spots only.
CIF supplies reciprocal metric for radial trends and A/B symmetry map, not intensity targets.
Anchor labels conditional, not experimental truth. Equal support set for A and B.
"""
import sys,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from scipy.stats import spearmanr
sys.path[:0]=['batch21'];import graph_eval as g
O=Path('batch27')
D=pd.read_csv(O/'observed_intensities.csv');D=D[D.quality_pass.eq(1)].copy()
AUD=pd.read_csv(O/'raw_audit.csv')
ANC=AUD[AUD.anchor.isin(['A','B'])].set_index('frame').anchor.to_dict()
PILOT={53,99};PREV=set(ANC);TARGETS=set(AUD[AUD.prior_candidate.eq(1)].frame)-PREV
MODES=['intensity_counts','large_aperture_counts','model_counts']
def can(h):
 a,b,c=map(int,h);return min((a,b,c),(-a,b,-c),(a,-b,c),(-a,-b,-c))
def swap(h):return can((h[2],-h[1],h[0]))
def radius(h):return float(np.linalg.norm(np.asarray(h)@g.B.T))
def prepare():
 rows=[]
 for f,df in D.groupby('frame'):
  temp=defaultdict(list)
  for r in df.itertuples():temp[can((r.h,r.k,r.l))].append(r)
  for h,rr in temp.items():
   vals=[float(np.median([np.log(getattr(v,m)) for v in rr])) for m in MODES]
   rows.append(dict(frame=int(f),h=h,hB=swap(h),orbit=min(h,swap(h)),n=len(rr),q=(radius(h)+radius(swap(h)))/2,**dict(zip(MODES,vals))))
 return rows
ROWS=prepare();BY=defaultdict(list)
for r in ROWS:BY[r['frame']].append(r)
def catalogue(ref_ids,mode='intensity_counts',labels=ANC,radial=True):
 # Group by actual P21/c symmetry, NOT by a/c pseudo orbit. Scale only anchors.
 rr=[]
 for i in ref_ids:
  for v in BY[i]:
   h=v['h'] if labels[i]=='A' else v['hB']
   rr.append((i,h,v[mode],radius(h)))
 if not rr:return {}
 # connected bipartite component to avoid cross-component arbitrary scales
 frames=sorted(set(t[0] for t in rr));hs=sorted(set(t[1] for t in rr));fi={v:k for k,v in enumerate(frames)};hi={v:k for k,v in enumerate(hs)};n=len(frames);m=len(hs)
 parent=np.arange(n+m)
 def root(a):
  while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
  return a
 for i,h,_,_ in rr:parent[root(fi[i])]=root(n+hi[h])
 comps=defaultdict(list)
 for i in frames:comps[root(fi[i])].append(i)
 largest=max(comps.values(),key=len);rr=[v for v in rr if v[0] in largest];frames=sorted(set(v[0] for v in rr));hs=sorted(set(v[1] for v in rr));fi={v:k for k,v in enumerate(frames)};hi={v:k for k,v in enumerate(hs)};n=len(frames);m=len(hs)
 X=np.zeros((len(rr),2*n+m));y=np.array([v[2] for v in rr]);ref_y=np.median(y);y-=ref_y
 for k,(i,h,_,q) in enumerate(rr):
  X[k,fi[i]]=1;X[k,n+fi[i]]=(q-.6)/.3 if radial else 0;X[k,2*n+hi[h]]=1
 # Frame scale weak ridge sets global offset; radial slope shrinkage represents uncertain partiality.
 reg=np.r_[np.full(n,.04),np.full(n,4.),np.full(m,.015)]
 w=np.ones(len(y))
 for _ in range(7):
  b=np.linalg.solve(X.T@(X*w[:,None])+np.diag(reg),X.T@(y*w));e=y-X@b;noise=max(.35,1.4826*np.median(abs(e-np.median(e))));w=np.minimum(1.,1.5*noise/np.maximum(abs(e),1e-9))
 out={}
 for h,j in hi.items():
  mask=X[:,2*n+j]==1;count=len({rr[k][0] for k in np.flatnonzero(mask)})
  std=max(.65,float(np.sqrt(np.mean(e[mask]**2)+noise**2/count)))
  out[h]=dict(mu=float(b[2*n+j]+ref_y),n=count,noise=std)
 return out
def evaluate_frame(i,cat,mode='intensity_counts',minsup=2,radial=True,seed=27007):
 # Same target observations for both branches. Neither one-sided coverage nor absent spots used.
 obs=[v for v in BY[i] if v['h'] in cat and v['hB'] in cat and min(cat[v['h']]['n'],cat[v['hB']]['n'])>=minsup]
 if not obs:return dict(n=0,informative=0,groups=0,verdict='not_evaluable',tests=0,agree=0,margin=np.nan)
 inf=sum(v['h']!=v['hB'] for v in obs);groups=sorted(set(v['orbit'] for v in obs));igs=len(set(v['orbit'] for v in obs if v['h']!=v['hB']))
 # Need independent informative orbit groups, not spot duplicates.
 row=dict(n=len(obs),informative=inf,groups=igs,verdict='not_evaluable',tests=0,agree=0,margin=np.nan)
 if inf<6 or igs<5 or len(obs)<7:return row
 y=np.array([v[mode] for v in obs]);pred=np.array([[cat[v[key]]['mu'] for v in obs] for key in ['h','hB']])
 q=np.array([v['q'] for v in obs]);z=(q-q.mean())/max(q.std(),1e-8);H=np.c_[np.ones(len(q)),z] if radial else np.ones((len(q),1))
 # Same uncertainty weighting for both candidate models, with robust floor.
 sig=np.array([max(cat[v['h']]['noise'],cat[v['hB']]['noise'],.65) for v in obs]);w=1/sig**2
 rng=np.random.default_rng(seed+i);tests=[]
 for rep in range(8):
  order=rng.permutation(len(groups));a={groups[k] for k in order[:len(groups)//2]};mask=np.array([v['orbit'] in a for v in obs])
  for tr in [mask,~mask]:
   te=~tr
   if tr.sum()<3 or te.sum()<2:continue
   if sum(v['h']!=v['hB'] for v,t in zip(obs,te) if t)<2 or sum(v['h']!=v['hB'] for v,t in zip(obs,tr) if t)<2:continue
   A=H[tr];W=w[tr];V=y[None,:]-pred
   reg=np.diag([1e-8,.8] if radial else [1e-8]);coef=np.linalg.solve(A.T@(A*W[:,None])+reg,A.T@(V[:,tr].T*W[:,None])).T
   err=V-coef@H.T;costtr=np.sum(w[tr]*err[:,tr]**2,axis=1);costte=np.sum(w[te]*err[:,te]**2,axis=1)
   tests.append((int(np.argmin(costtr)),int(np.argmin(costte)),float(costte[0]),float(costte[1]),float(np.mean(err[0,te]**2)),float(np.mean(err[1,te]**2))))
 if len(tests)<8:return row
 t=np.array(tests);win=int(np.argmin(t[:,2:4].sum(axis=0)));agree=float(np.mean((t[:,0]==win)&(t[:,1]==win)));rms=np.sqrt(t[:,4:6].mean(axis=0));margin=float(rms[1]-rms[0])
 row.update(tests=len(t),agree=agree,margin=margin,RMS_A=float(rms[0]),RMS_B=float(rms[1]),verdict='A' if win==0 and agree==1 and margin>=.15 else 'B' if win==1 and agree==1 and margin<=-.15 else 'unresolved')
 return row
def main():
 t=time.time();ids=sorted(ANC);primary=catalogue(ids);print('catalog refs',len(primary),'>=2',sum(v['n']>=2 for v in primary.values()),flush=True)
 # Leave one anchor out for every anchor control: never evaluate a frame using its own measurements in the reference.
 refalt={m:catalogue(ids,m) for m in MODES}
 delete=[catalogue([i for j,i in enumerate(ids) if j%5!=k]) for k in range(5)]
 # Reference-label Monte Carlo null: permute mean intensities within radial shells, preserve support and uncertainties.
 rng=np.random.default_rng(27555);nullcats=[]
 hr=list(primary);bins=defaultdict(list)
 for h in hr:bins[int(radius(h)/.12)].append(h)
 for _ in range(25):
  p={h:dict(v) for h,v in primary.items()}
  for hs in bins.values():
   vv=rng.permutation([primary[h]['mu'] for h in hs])
   for h,v in zip(hs,vv):p[h]['mu']=float(v)
  nullcats.append(p)
 rows=[];controls=[]
 for i in range(1,665):
  if i in PILOT:
   rows.append(dict(frame=i,status='pilot',verdict='not_evaluable'));continue
  if i in ANC:
   # LOO reference, same threshold and holdout.
   z=evaluate_frame(i,catalogue([k for k in ids if k!=i]))
   controls.append(dict(frame=i,anchor=ANC[i],**z))
   rows.append(dict(frame=i,status='anchor',**z));continue
  p=evaluate_frame(i,primary);b=evaluate_frame(i,primary,minsup=1) # exploratory sparse support only
  row=dict(frame=i,status='new_target' if i in TARGETS else 'other',**p,sparse_support1_verdict=b['verdict'],sparse_support1_n=b['n'],sparse_support1_groups=b['groups'])
  if p['verdict'] in ('A','B'):
   v=p['verdict'];alt=[evaluate_frame(i,refalt[m],m) for m in MODES[1:]]+[evaluate_frame(i,primary,radial=False)]
   stress=[evaluate_frame(i,c) for c in delete]
   # All alternative extraction/scale models must agree. At least 3 delete-folds evaluate+agree, no contrary verdict.
   rows2=[x['verdict'] for x in alt];dr=[x['verdict'] for x in stress]
   row.update(large_verdict=rows2[0],model_verdict=rows2[1],scale_only_verdict=rows2[2],delete_agrees=sum(x==v for x in dr),delete_opp=sum(x in ('A','B') and x!=v for x in dr),strict=int(all(x==v for x in rows2) and sum(x==v for x in dr)>=3 and not any(x in ('A','B') and x!=v for x in dr)))
  else:row['strict']=0
  rows.append(row)
 df=pd.DataFrame(rows);df.to_csv(O/'frame_results.csv',index=False);co=pd.DataFrame(controls);co.to_csv(O/'anchor_LOO.csv',index=False)
 # Null on only the same eligible frames; threshold fixed. Null label hits assess spurious unanimous selections, not calibrated FDR.
 elig=df[(df.status.isin(['new_target','other']))&(df.tests.fillna(0)>=8)].frame.tolist();null=[]
 for j,c in enumerate(nullcats):
  p=[evaluate_frame(i,c)['verdict'] for i in elig];null.append(dict(rep=j,verdicts=sum(v in ('A','B') for v in p),prior_candidate_verdicts=sum(v in ('A','B') and i in TARGETS for i,v in zip(elig,p))))
 pd.DataFrame(null).to_csv(O/'reference_scramble_controls.csv',index=False)
 pd.DataFrame([dict(h=h[0],k=h[1],l=h[2],**v) for h,v in primary.items()]).to_csv(O/'empirical_reference.csv',index=False)
 cands=df[df.status=='new_target'];strict=cands[cands.strict.eq(1)];screen=cands[cands.verdict.isin(['A','B'])]
 out=dict(TIFF=664,usable_observations=int(len(D)),usable_frames=int(D.frame.nunique()),anchors=len(ANC),catalogue_hkl=len(primary),catalogue_hkl_support2=sum(v['n']>=2 for v in primary.values()),prior_original_unresolved=len(TARGETS),prior_unresolved_nonpilot=len(TARGETS-PILOT),primary_evaluable_targets=int(cands.tests.ge(8).sum()),primary_preferences=int(len(screen)),strict_preferences=int(len(strict)),primary_frames=screen.frame.tolist(),strict_frames=strict.frame.tolist(),sparse1_evaluable_preferences=int(cands.sparse_support1_verdict.isin(['A','B']).sum()),LOO_anchors_evaluable=int(co.tests.ge(8).sum()),LOO_anchor_preferred=int(co.verdict.isin(['A','B']).sum()),LOO_anchor_agreement=int((co.verdict==co.anchor).sum()),LOO_anchor_conflicts=int((co.verdict.isin(['A','B'])&co.verdict.ne(co.anchor)).sum()),scramble_mean_candidate_preferences=float(pd.DataFrame(null).prior_candidate_verdicts.mean()),scramble_max_candidate_preferences=int(pd.DataFrame(null).prior_candidate_verdicts.max()),certified=0,warning='Conditional anchor labels (no external truth), targets independent of reference but previous fits use same dataset, no missing reflections used. Empirical intensity model not calibrated for PED partiality/dynamics.')
 (O/'summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2));print('seconds',time.time()-t,flush=True)
if __name__=='__main__':main()
