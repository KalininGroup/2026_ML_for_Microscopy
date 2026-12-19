import csv,json,zipfile,time,sys,importlib.util
from collections import defaultdict
from types import SimpleNamespace
from pathlib import Path
import numpy as np
exec(open('actual_constrained_test.py').read().split('summary=[];details=[]')[0])
spec=importlib.util.spec_from_file_location('indexer','inputs/Hackaton/03_geometric_indexing.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with zipfile.ZipFile('inputs/Aspirin_Hackathon_Step02.zip') as z:
 import io
 v=list(csv.DictReader(io.StringIO(z.read('results/step02/reciprocal_lattice.csv').decode())))
lat=np.array([[float(r[k]) for k in ('gx_A^-1','gy_A^-1','gz_A^-1')] for r in v]);lat=lat[np.linalg.norm(lat,axis=1)<.8]
settings=SimpleNamespace(kv=200,precession=1,z_margin=.012,tol_px=1.75,center_px=4,pairs=45,refine=24)
idx=m.Indexer(B,lat,cal,settings)
calmodels=json.load(open('actual_constrained_cal.json'))
groups=defaultdict(list)
for r in read('step04/refined_spots.csv'):
 if r['accepted']=='1':groups[r['frame']].append(r)
out=[]
for i in (53,99):
 f=fs[i-1];r=next(r for r in data if r['frame']==i);mo=calmodels[fold[i]]
 rr=groups[f['frame']]
 xy=np.array([[float(s['x_refined_px']),-float(s['y_refined_px'])] for s in rr])
 q=xy-[float(f['center_x_px']),-float(f['center_y_px'])];p=xy-[255.5,-255.5]
 q=(q+features(q,p)@np.array(mo['theta']))@mat(mo['x']).T*cal
 snr=np.array([float(s['snr']) for s in rr])
 n=len(q)
 for seed in [2026+i,926+i]+[12000+i+j*101 for j in range(12)]:
  start=time.time();order=np.random.default_rng(seed).permutation(n)
  te=order[:max(4,n//3)];tr=order[len(te):]
  best,alt,_=idx.index(q[tr],snr[tr])
  if alt is None:out.append(dict(frame=i,seed=seed,n=n,train=len(tr),test=len(te),status='no_candidate'));continue
  # A/B were fitted from training observations only. Compare strict holdout assignments.
  R,o,h,p,e,v=best;R2,o2,h2,p2,e2,v2=alt
  ha,pa,ea,va=idx.assign(R,o,q[te]);hb,pb,eb,vb=idx.assign(R2,o2,q[te])
  # Compare shared distinct, pseudo-related HKL assignments; no refitting on test.
  paired=(va&vb&np.all(hb==ha@T.T,axis=1))
  d=(eb[paired]**2-ea[paired]**2)
  old={str(z['spot_id']):np.array([int(z[k+'_A']) for k in 'hkl']) for z in audit if int(z['frame'])==i and z['source']=='original' and z['geometry_B_pass']=='1'}
  shared=[(ha[k],old[str(rr[j]['spot_id'])]) for k,j in enumerate(te) if paired[k] and str(rr[j]['spot_id']) in old]
  syms=[np.eye(3,dtype=int),np.diag([-1,1,-1]),-np.eye(3,dtype=int),np.diag([1,-1,1])]
  na=max((sum(np.array_equal(a,b@S.T) for a,b in shared) for S in syms),default=0)
  nb=max((sum(np.array_equal(a,b@T.T@S.T) for a,b in shared) for S in syms),default=0)
  align='old_A' if na>nb and na>=max(3,.7*len(shared)) else 'old_B' if nb>na and nb>=max(3,.7*len(shared)) else 'unmatched'
  row=dict(frame=i,seed=seed,n=n,train=len(tr),test=len(te),status='candidate',train_A=int(v.sum()),train_B=int(v2.sum()),test_A=int(va.sum()),test_B=int(vb.sum()),test_paired=int(paired.sum()),delta_paired=float(d.sum()),shared_old=len(shared),alignment_A=na,alignment_B=nb,new_A_corresponds_to=align,delta_old_B_minus_A=float(d.sum())*(1 if align=='old_A' else -1) if align!='unmatched' else '',time_s=round(time.time()-start,2))
  out.append(row);print(row,flush=True)
with open('actual_blind_reindex_stress.csv','w',newline='') as f:
 fields=list(dict.fromkeys(k for r in out for k in r)); w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(out)
