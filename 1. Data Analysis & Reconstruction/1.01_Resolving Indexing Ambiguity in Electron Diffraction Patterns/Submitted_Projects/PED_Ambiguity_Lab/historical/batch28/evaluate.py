"""Grouped holdout log predictive scoring; integrate over orientation/thickness.
Noise floors, quadrature and priors are sensitivity scenarios, not calibrated
experimental uncertainties. No probability-of-correct-label interpretation.
"""
from model import *
from scipy.special import logsumexp
# Scenario definitions fixed before viewing any evidence scores.
SCEN=[('base',1.,'log','I',True),('low_noise',.65,'log','I',True),('high_noise',1.4,'log','I',True),('linear_thickness',1.,'linear','I',True),('large_aperture',1.,'log','alt',True),('gaussian_counts',1.,'log','model',True),('scale_only',1.,'log','I',False)]
STRESS=[('dense',1.,'log','I',True),('wide',1.,'log','I',True),('low',1.,'log','I',True),('high',1.,'log','I',True)]
def partitions(a,i):
 rg=np.random.default_rng(28282+i);groups=a['groups'];orb=a['orbits']
 for rep in range(8):
  p=rg.permutation(len(groups));v={groups[j] for j in p[:len(groups)//2]};z=np.array([o in v for o in orb])
  if z.sum()<4 or (~z).sum()<4:continue
  for dr,tr in enumerate((z,~z)):yield rep,dr,tr
def logs(P):
 return np.log(P+np.maximum(.03*np.median(P,axis=-1,keepdims=True),1e-30)).reshape(2,-1,P.shape[-1])
def prior(kind):
 # Equal log-grid mass, alternative linear-thickness integral via trapezoidal cell widths.
 if kind=='log':w=np.ones(len(TH));w[[0,-1]]=.5
 else:
  mid=(TH[1:]+TH[:-1])/2;w=np.diff(np.r_[TH[0],mid,TH[-1]])
 w/=w.sum();return np.log((OW[:,None]*w[None,:]).ravel())
def check(i,P,scenario,override=None):
 name,noise,kind,source,radial=scenario;a=DATA[i];h=a['h'];n=len(h)
 y=np.log(a[source]) if override is None else override
 q=(np.linalg.norm(h@g.B.T,axis=1)+np.linalg.norm((h@g.T.T)@g.B.T,axis=1))/2
 q=(q-q.mean())/max(q.std(),1e-8)
 orb=a['orbits'];weights=np.array([1/orb.count(o) for o in orb])
 s=np.sqrt(noise**2+a['rel']**2+np.minimum(abs(np.log(a['alt']/a['I'])),.5)**2)
 L=logs(P);lp=prior(kind);out=[]
 for rep,dr,tr in partitions(a,i):
  te=~tr;E=y-L;W=weights[tr]/s[tr]**2;v=E[:,:,tr];x=q[tr]
  # IRLS for Student-t5 with fixed radial prior N(0,1) (slope, log intensity).
  WW=np.broadcast_to(W,v.shape).copy()
  for _ in range(3):
   sw=WW.sum(-1);sx=(WW*x).sum(-1);sxx=(WW*x*x).sum(-1)+1.
   sy=(WW*v).sum(-1);sxy=(WW*v*x).sum(-1)
   if radial:
    slope=(sxy-sx*sy/sw)/(sxx-sx*sx/sw);slope=np.clip(slope,-1.5,1.5)
   else:slope=np.zeros_like(sy)
   off=(sy-sx*slope)/sw
   er=v-off[:,:,None]-slope[:,:,None]*x
   WW=W*5/(4+(er/s[tr])**2)
  e=E-off[:,:,None]-slope[:,:,None]*q
  ll=-2.5*np.log1p((e/s)**2/4)*weights # group-normalized pseudo-log likelihood; common constants cancel.
  LL=ll[:,:,tr].sum(-1)-.5*slope*slope
  evidence=logsumexp(LL+lp,axis=1);post=LL+lp-evidence[:,None]
  pred=logsumexp(post+ll[:,:,te].sum(-1),axis=1)
  # Posterior expected log intensity; predictive RMS on reserved observations.
  mean_err=np.sum(np.exp(post)[:,:,None]*e[:,:,te],axis=1)
  rms=np.sqrt(np.sum(mean_err**2*weights[te],axis=1)/weights[te].sum())
  # Marginalized thickness is a nuisance distribution, NOT a thickness measurement.
  wt=np.exp(post).reshape(2,len(NODE),len(TH)).sum(1)
  # Both train and heldout evidence must favor same sign; heldout margin per orbit.
  out.append(dict(rep=rep,direction=dr,train_A=evidence[0]/weights[tr].sum(),train_B=evidence[1]/weights[tr].sum(),test_A=pred[0]/weights[te].sum(),test_B=pred[1]/weights[te].sum(),rms_A=rms[0],rms_B=rms[1],tmean_A=wt[0]@TH,tmean_B=wt[1]@TH,ng_train=weights[tr].sum(),ng_test=weights[te].sum()))
 return pd.DataFrame(out)
def verdict(v):
 if len(v)!=16:return 'not_evaluable',float('nan'),float('nan'),float('nan'),0.
 tr=v.train_A-v.train_B;te=v.test_A-v.test_B
 a=float(np.sqrt(np.mean(v.rms_A**2)));b=float(np.sqrt(np.mean(v.rms_B**2)))
 delta=float(te.mean());agree=float(max(((tr>0)&(te>0)).mean(),((tr<0)&(te<0)).mean()))
 # Predeclared minimum effect and adequacy; stringent unanimity; don't promote ties.
 for label,sign,r1,r2 in [('A',1,a,b),('B',-1,b,a)]:
  if (sign*tr>0).all() and (sign*te>0).all() and sign*delta>=.15 and r2-r1>=.15 and r1<=1.5:return label,delta,a,b,agree
 return 'unresolved',delta,a,b,agree
def evaluate_one(i,mode='base',scenarios=SCEN):
 z=np.load(P/f'{mode}_{i}.npz');assert np.array_equal(z['h'],DATA[i]['h'])
 row=dict(frame=i,**{k:v for k,v in META[i].items() if k!='frame'},geom_rms_A=float(z['rms'][0]),geom_rms_B=float(z['rms'][1]),orient_sd_min_A=float(z['sig'][0,0]),orient_sd_max_A=float(z['sig'][0,1]),orient_sd_min_B=float(z['sig'][1,0]),orient_sd_max_B=float(z['sig'][1,1]),flux=float(z['flux']))
 details=[]
 for s in scenarios:
  v=check(i,z['pred'],s);lab,delta,a,b,agree=verdict(v);name=s[0]
  row.update({name+'_verdict':lab,name+'_delta':delta,name+'_RMS_A':a,name+'_RMS_B':b,name+'_agreement':agree,name+'_tests':len(v)})
  v.insert(0,'scenario',name);v.insert(0,'frame',i);details.append(v)
 names=[s[0] for s in scenarios];labs=[row[n+'_verdict'] for n in names]
 branch=labs[0] if labs[0] in ('A','B') and len(set(labs))==1 else 'unresolved'
 # Absolute geometric adequacy and no substantial geometric contradiction.
 if branch in ('A','B'):
  other='B' if branch=='A' else 'A'
  if row['geom_rms_'+branch]>1.5 or row['geom_rms_'+branch]-row['geom_rms_'+other]>.30:branch='unresolved'
 row['scenario_consensus']=branch
 return row,pd.concat(details,ignore_index=True)
def runbase():
 t=time.time();rows=[];detail=[]
 for i in DATA:
  r,v=evaluate_one(i);rows.append(r);detail.append(v)
 df=pd.DataFrame(rows);df.to_csv(O/'base_frame_results.csv',index=False);pd.concat(detail).to_csv(O/'base_holdout.csv',index=False)
 print('base primary',df.base_verdict.value_counts().to_dict(),'all scenarios',df.scenario_consensus.value_counts().to_dict(),flush=True)
 print(df[df.scenario_consensus.isin(['A','B'])][['frame','prior_branch','scenario_consensus','base_delta','base_RMS_A','base_RMS_B']].to_string(index=False),flush=True)
 print('base seconds',time.time()-t,flush=True)
 return df
def runstress(df):
 # Stress all survivors plus 429/591 and all 26 prior controls; no selection from heldout intensity for final threshold.
 ids=sorted(set(df[df.scenario_consensus.isin(['A','B'])].frame)|({429,591}|PREV)&set(DATA))
 d.precompute()
 for s in STRESS:batch(ids,s[0])
 rows=[];detail=[]
 for i in ids:
  r={'frame':i}
  for s in STRESS:
   rr,v=evaluate_one(i,s[0],[s]);n=s[0]
   r.update({k:v for k,v in rr.items() if k.startswith(n+'_')});detail.append(v)
  rows.append(r)
 stress=pd.DataFrame(rows);stress.to_csv(O/'stress_frame_results.csv',index=False);pd.concat(detail).to_csv(O/'stress_holdout.csv',index=False)
 df=df.merge(stress,on='frame',how='left')
 df['pre_null']=df.apply(lambda r:r.scenario_consensus if r.scenario_consensus in ('A','B') and all(r[s[0]+'_verdict']==r.scenario_consensus for s in STRESS) else 'unresolved',axis=1)
 df.to_csv(O/'combined_frame_results.csv',index=False)
 print('pre_null',df.pre_null.value_counts().to_dict(),flush=True)
 print(df[df.pre_null.isin(['A','B'])][['frame','prior_branch','pre_null','base_delta','base_RMS_A','base_RMS_B']].to_string(index=False),flush=True)
 return df
if __name__=='__main__':
 df=runbase();runstress(df)
