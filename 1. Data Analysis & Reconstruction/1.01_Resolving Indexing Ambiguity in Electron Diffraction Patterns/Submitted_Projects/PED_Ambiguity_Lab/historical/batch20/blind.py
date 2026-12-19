"""All 155 frames: independent train-only orientation search; paired holdout benchmark.
Truth unknown in experimental frames. Assigned test spots are geometric matches, not certified HKL."""
import csv,json,zipfile,io,importlib.util,time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from types import SimpleNamespace
from pathlib import Path
from evaluate import *
spec=importlib.util.spec_from_file_location('indexer','inputs/Hackaton/03_geometric_indexing.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with zipfile.ZipFile('inputs/Aspirin_Hackathon_Step02.zip') as z:v=list(csv.DictReader(io.StringIO(z.read('results/step02/reciprocal_lattice.csv').decode())))
lat=np.array([[float(r[k]) for k in ('gx_A^-1','gy_A^-1','gz_A^-1')] for r in v]);lat=lat[np.linalg.norm(lat,axis=1)<.8]
idx=m.Indexer(B,lat,cal,SimpleNamespace(kv=200,precession=1,z_margin=.012,tol_px=1.75,center_px=4,pairs=45,refine=24))
oldrows=defaultdict(list);allspots=defaultdict(list)
for s in audit:
 if s['source'] in ('original','pattern_rescued') and s['geometry_B_pass']=='1':oldrows[int(s['frame'])].append(s)
for (name,j),s in rf.items():allspots[name].append(s)
screen=list(csv.DictReader(open('batch20/frame_screen.csv')));short={int(r['frame']) for r in screen if r['consensus'] in ('A','B') or r['original'] in ('A','B')}
# additional grouped partitions for these candidates, fixed seeds, independent of earlier split sets
basic=[3011,4093,5209];confirm=[6217,7219,8219,9211,10211,11219,12211]
def worker(i):
 f=fs[i-1];rr=allspots[f['frame']];n=len(rr);mo=calmodels[fold.get(i,i%5)]
 if n<9:return []
 old={str(z['spot_id']):np.array([int(z[k+'_A']) for k in 'hkl']) for z in oldrows[i]}
 xy0=np.array([[float(model_centers[i,s['spot_id']]['x_original']),-float(model_centers[i,s['spot_id']]['y_original'])] for s in rr]);xy1=np.array([[float(model_centers[i,s['spot_id']]['x_consensus']),-float(model_centers[i,s['spot_id']]['y_consensus'])] for s in rr])
 beam=np.array([float(f['center_x_px']),-float(f['center_y_px'])]);g0=list(range(n))
 def root(j):
  while g0[j]!=j:j=g0[j]
  return j
 def union(j,k):g0[root(j)]=root(k)
 for j in range(n):
  for k in range(j):
   sj,sk=rr[j]['spot_id'],rr[k]['spot_id']
   if sj in old and sk in old and orbit(old[sj])==orbit(old[sk]):union(j,k)
   if np.linalg.norm(xy0[j]+xy0[k]-2*beam)<5:union(j,k)
 g=np.array([root(j) for j in range(n)]);gu=np.unique(g);snr=np.array([float(s['snr']) for s in rr]);out=[]
 if len(gu)<6:return []
 qs={}
 for method,xy in [('original',xy0),('consensus',xy1)]:
  q=xy-beam;p=xy-[255.5,-255.5];qs[method]=(q+features(q,p)@np.array(mo['theta']))@mat(mo['x']).T*cal
 for seed in basic+(confirm if i in short else []):
  order=np.random.default_rng(seed+i).permutation(gu);te=np.flatnonzero(np.isin(g,order[:max(3,len(gu)//3)]));tr=np.flatnonzero(~np.isin(g,order[:max(3,len(gu)//3)]))
  if len(tr)<6 or len(te)<3:continue
  for method in ('original','consensus'):
   q=qs[method]
   base=dict(frame=i,method=method,seed=seed,n=n,groups=len(gu),train=len(tr),test=len(te),train_matches=0,test_matches=0,test_penalized_rms=1.75,paired_matches=0,old_alignment='',delta_old_B_minus_A='',old_shared=0,branch_test_matches_A='',branch_test_matches_B='')
   try:best,alt,_=idx.index(q[tr],snr[tr])
   except (ValueError,RuntimeError,IndexError,np.linalg.LinAlgError):best=alt=None
   if best is None:out.append(base);continue
   R,o,h,p,e,v=best;ha,pa,ea,va=idx.assign(R,o,q[te]);base.update(train_matches=int(v.sum()),test_matches=int(va.sum()),test_penalized_rms=float(np.sqrt(np.mean(np.where(va,ea**2,1.75**2)))))
   if alt is None:out.append(base);continue
   R2,o2,h2,p2,e2,v2=alt;hb,pb,eb,vb=idx.assign(R2,o2,q[te]);paired=(va&vb&np.all(hb==ha@T.T,axis=1));d=(eb[paired]**2-ea[paired]**2)
   shared=[(ha[k],old[str(rr[j]['spot_id'])]) for k,j in enumerate(te) if paired[k] and str(rr[j]['spot_id']) in old]
   syms=[np.eye(3,dtype=int),np.diag([-1,1,-1]),-np.eye(3,dtype=int),np.diag([1,-1,1])]
   na=max((sum(np.array_equal(a,b@S.T) for a,b in shared) for S in syms),default=0);nb=max((sum(np.array_equal(a,b@T.T@S.T) for a,b in shared) for S in syms),default=0)
   align='A' if na>nb and na>=max(3,.7*len(shared)) else 'B' if nb>na and nb>=max(3,.7*len(shared)) else ''
   base.update(paired_matches=int(paired.sum()),old_shared=len(shared),old_alignment=align,delta_old_B_minus_A=float(d.sum())*(1 if align=='A' else -1) if align else '',branch_test_matches_A=int(va.sum() if align=='A' else vb.sum()) if align else '',branch_test_matches_B=int(vb.sum() if align=='A' else va.sum()) if align else '')
   out.append(base)
 return out
if __name__=='__main__':
 out=[];t=time.time();n=0;cache=Path('batch20/blind_checkpoints');cache.mkdir(exist_ok=True)
 done={int(p.stem) for p in cache.glob('*.json')};n=len(done)
 with ProcessPoolExecutor(max_workers=8) as ex:
  futures={ex.submit(worker,i):i for i in selected if i not in done}
  for fut in as_completed(futures):
   i=futures[fut];r=fut.result();(cache/f'{i}.json').write_text(json.dumps(r));n+=1
   if n%10==0 or n==len(selected):print('blind',n,'/',len(selected),'seconds',round(time.time()-t,1),flush=True)
 for i in selected:out.extend(json.loads((cache/f'{i}.json').read_text()))
 write('batch20/blind_tests.csv',out)
 print('done',len(out),flush=True)
