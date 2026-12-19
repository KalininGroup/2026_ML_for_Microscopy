# Reuse diagnostic definitions, without rerunning the outer CV loop.
exec(open('actual_constrained_test.py').read().split('summary=[];details=[]')[0])
selected=[27,53,466,568,19,586,99,143,210,580,164,579]
test=[r for r in data if r['frame'] in selected]
train=[r for r in data if r['frame'] not in selected]
def holding(r,y,seed):
 n=len(y);groups=r['groups']; order=np.random.default_rng(seed+r['frame']).permutation(len(groups))
 folds={groups[j]:k%4 for k,j in enumerate(order)}
 err=np.full((n,2),np.nan);gate=np.zeros((n,2),bool)
 for k in range(4):
  te=np.array([folds[t]==k for t in r['orbits']]);tr=~te
  if tr.sum()<6 or not te.any():continue
  ff=pair(r,y,tr,robust=True,double=True)
  for b,f in enumerate(ff):
   R,o,*_=f;lab=r['gs'][b][te]@R.T
   e=y[te]-lab[:,:2]-o;err[te,b]=np.sum(e*e,axis=1)
   rad=np.linalg.norm(lab[:,:2],axis=1)*cal
   gate[te,b]=np.abs(lab[:,2]*cal+.5*.025079*rad**2)<np.sin(np.deg2rad(1))*rad+.012
 if not np.isfinite(err).all():return None
 d=err[:,1]-err[:,0];groups_d=np.array([sum(d[i] for i,h in enumerate(r['orbits']) if h==group) for group in groups])
 boot=np.random.default_rng(seed+r['frame']).choice(groups_d,(1000,len(groups)),replace=True).sum(axis=1)
 lo,hi=np.percentile(boot,[2.5,97.5]);mean=np.mean(err,axis=0);sig2=max(.35**2,min(mean)/2)
 return dict(A=float(np.sqrt(mean[0])),B=float(np.sqrt(mean[1])),d=float(d.sum()),score=float(d.sum()/sig2),
             lo=float(lo),hi=float(hi),gate_A=float(gate[:,0].mean()),gate_B=float(gate[:,1].mean()),
             pass_A=float((err[:,0]<1.75**2).mean()),pass_B=float((err[:,1]<1.75**2).mean()))
# Calibrate from 129 other frames, and bootstrap sampling / split stress.
rng=np.random.default_rng(192020)
models=[]
for k in range(6):
 tr=train if k==0 else [train[j] for j in rng.integers(0,len(train),len(train))]
 theta=distortion(tr);x=fit_cal(tr,theta,its=5)
 models.append((theta,x));print('cal',k,'linear',x,'radial',theta[-1],flush=True)
out=[]
for r in test:
 for k,(theta,x) in enumerate(models):
  for seed in (2000,9000,18000):
   y=correction(r,theta)@mat(x).T
   z=holding(r,y,seed);z0=holding(r,r['q'],seed);out.append(dict(frame=r['frame'],bootstrap=k,split_seed=seed,nominal_A=z0['A'],nominal_B=z0['B'],**z))
 print('frame',r['frame'],'score range',np.percentile([z['score'] for z in out if z['frame']==r['frame']],[0,25,50,75,100]),'sign stable',sum(z['d']>0 for z in out if z['frame']==r['frame']),'/18',flush=True)
with open('actual_constrained_stress.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
for r in test:
 rr=[z for z in out if z['frame']==r['frame']]
 print('frame',r['frame'],'A/B median RMS',np.median([z['A'] for z in rr]),np.median([z['B'] for z in rr]),'score interval',min(z['score'] for z in rr),max(z['score'] for z in rr),'CI nonzero consistent',sum(z['lo']>0 or z['hi']<0 for z in rr),'gate',min(z['gate_A'] for z in rr),min(z['gate_B'] for z in rr))
