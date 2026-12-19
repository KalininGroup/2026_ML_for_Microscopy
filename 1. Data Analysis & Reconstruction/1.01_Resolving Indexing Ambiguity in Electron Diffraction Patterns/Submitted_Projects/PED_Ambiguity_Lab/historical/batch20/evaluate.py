"""Conditional geometric preference benchmark, using fixed paired HKLs.
Three grouped partitions for screen + three confirmation partitions.
The thresholds are predeclared pilot heuristics, not calibrated confidence."""
import csv,json,time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
exec(open('actual_constrained_test.py').read().split('summary=[];details=[]')[0])
PILOT={53,99};SEEDS=[2000,9000,18000,27000,36000,45000]
model_centers={(int(s['frame']),s['spot_id']):s for s in csv.DictReader(open('batch20/consensus_centers.csv'))}
calmodels=json.load(open('batch20/calibrations.json'))
profiles={r['frame']:r for r in data}
selected=[int(s['frame']) for s in read('step19/frame_metric_evidence.csv') if s['reason']!='outside candidate set']
def usable(r):
 return len(r['h'])>=8 and len(r['groups'])>=5 and np.linalg.matrix_rank(r['h']-r['h'].mean(axis=0))>=2
def raw_xy(r,method):
 i=r['frame'];f=fs[i-1];ids=[s['spot_id'] for s in rows[i]]
 xy=np.array([[float(model_centers[i,j]['x_'+method]),-float(model_centers[i,j]['y_'+method])] for j in ids])
 beam=np.array([float(f['center_x_px']),-float(f['center_y_px'])]);return xy-beam,xy-[255.5,-255.5]
def cv(r,y,seed):
 n=len(y);groups=r['groups'];order=np.random.default_rng(seed+r['frame']).permutation(len(groups));parts={groups[j]:k%4 for k,j in enumerate(order)}
 err=np.full((n,2),np.nan);gate=np.zeros((n,2),bool)
 for k in range(4):
  te=np.array([parts[t]==k for t in r['orbits']]);tr=~te
  if tr.sum()<6 or not te.any():return None
  ff=pair(r,y,tr,robust=True,double=True)
  for b,f in enumerate(ff):
   R,o,*_=f;lab=r['gs'][b][te]@R.T;e=y[te]-lab[:,:2]-o;err[te,b]=np.sum(e*e,axis=1)
   rad=np.linalg.norm(lab[:,:2],axis=1)*cal
   gate[te,b]=np.abs(lab[:,2]*cal+.5*.025079*rad**2)<=np.sin(np.deg2rad(1))*rad+.012
 if not np.isfinite(err).all():return None
 d=err[:,1]-err[:,0];gd=np.array([sum(d[j] for j,g in enumerate(r['orbits']) if g==og) for og in groups])
 boot=np.random.default_rng(seed+r['frame']).choice(gd,(1500,len(gd)),replace=True).sum(axis=1)
 a,b=np.sqrt(err.mean(axis=0));score=d.sum()/max(.35**2,min(a*a,b*b)/2)
 return dict(A=float(a),B=float(b),d=float(d.sum()),score=float(score),lo=float(np.percentile(boot,2.5)),hi=float(np.percentile(boot,97.5)),gate_A=float(gate[:,0].mean()),gate_B=float(gate[:,1].mean()),matches_A=int((err[:,0]<1.75**2).sum()),matches_B=int((err[:,1]<1.75**2).sum()))
def verdict(rr):
 if not rr or any(z is None for z in rr):return 'not_evaluable'
 # Test *both* branches symmetrically and require all stress/partition runs.
 for branch,sgn in [('A',1),('B',-1)]:
  if all(sgn*z['score']>=9 and (z['lo']>0 if sgn==1 else z['hi']<0) and z['gate_'+branch]>=.85 and z[branch]<=1.25 for z in rr):return branch
 return 'unresolved'
def run_protocol(r,ys):
 rr=[]
 for seed in SEEDS:
  for name,y in ys:
   z=cv(r,y,seed)
   if z is None:return [],'not_evaluable'
   rr.append(dict(seed=seed,calibration=name,**z))
  # Only a predeclared screen at exactly three splits. If failed, stop;
  # keep all three splits for apples-to-apples error/coverage comparison.
  if seed==SEEDS[2] and verdict(rr)=='unresolved':return rr,'unresolved'
 return rr,verdict(rr)
def worker(i):
 if i not in profiles:return dict(frame=i,n=len(rows[i]),status='not_evaluable',reason='fewer than eight original paired observations (or rescued pattern without Step07 orientation)',rows=[],methods={})
 r=profiles[i];n=len(r['h'])
 if not usable(r):return dict(frame=i,n=n,status='not_evaluable',reason='insufficient orbits or reciprocal rank',rows=[],methods={})
 out=[];method_status={};mo=calmodels[fold[i]]
 for method in ('original','consensus'):
  q,p=raw_xy(r,method);y=(q+features(q,p)@np.array(mo['theta']))@mat(mo['x']).T
  rr,st=run_protocol(r,[('nominal',q),('crossfit',y)])
  # Original and consensus both tested, no selection based on branch.
  out.extend(dict(frame=i,method=method,n=n,groups=len(r['groups']),**z) for z in rr)
  method_status[method]=st
 return dict(frame=i,n=n,groups=len(r['groups']),status='evaluated' if all(v!='not_evaluable' for v in method_status.values()) else 'not_evaluable',reason='',rows=out,methods=method_status)
def write(p,rr):
 fields=list(dict.fromkeys(k for r in rr for k in r))
 with open(p,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
if __name__=='__main__':
 t=time.time();out=[]
 with ProcessPoolExecutor(max_workers=8) as ex:
  futures={ex.submit(worker,i):i for i in selected}
  for fut in as_completed(futures):
   o=fut.result();out.append(o)
   if len(out)%10==0 or len(out)==len(selected):print('conditional',len(out),'/',len(selected),'seconds',round(time.time()-t,1),flush=True)
 out.sort(key=lambda r:r['frame']);write('batch20/conditional_tests.csv',[z for r in out for z in r['rows']])
 write('batch20/frame_screen.csv',[dict(frame=r['frame'],pilot=int(r['frame'] in PILOT),n=r['n'],groups=r.get('groups',''),status=r['status'],reason=r['reason'],original=r['methods'].get('original','not_evaluable'),consensus=r['methods'].get('consensus','not_evaluable')) for r in out])
 print('original screened',[(r['frame'],r['methods'].get('original')) for r in out if r['methods'].get('original') in ('A','B')])
 print('consensus screened',[(r['frame'],r['methods'].get('consensus')) for r in out if r['methods'].get('consensus') in ('A','B')])
