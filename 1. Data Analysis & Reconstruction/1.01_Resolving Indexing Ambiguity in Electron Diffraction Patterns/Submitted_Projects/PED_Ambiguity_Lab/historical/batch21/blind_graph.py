"""Reindex training observations from scratch; graph-refine same training HKLs.
All 664 audited; insufficient training/test observations receive no decision."""
import csv,json,zipfile,io,importlib.util,time
from collections import defaultdict
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor,as_completed
from anchor_eval import *
spec=importlib.util.spec_from_file_location('indexer','inputs/Hackaton/03_geometric_indexing.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with zipfile.ZipFile('inputs/Aspirin_Hackathon_Step02.zip') as z:v=list(csv.DictReader(io.StringIO(z.read('results/step02/reciprocal_lattice.csv').decode())))
lat=np.array([[float(r[k]) for k in ('gx_A^-1','gy_A^-1','gz_A^-1')] for r in v]);lat=lat[np.linalg.norm(lat,axis=1)<.8]
idx=m.Indexer(B,lat,cal,SimpleNamespace(kv=200,precession=1,z_margin=.012,tol_px=1.75,center_px=4,pairs=45,refine=24))
old={i:{j:h for j,h in zip(r['ids'],r['h'])} for i,r in profiles.items()}
# Also group and name provisional pre-existing HKLs in frames lacking enough paired vertices.
for i,f in enumerate(fs,1):
 if i not in old:old[i]={r['spot_id']:np.array([int(r[k+'_A']) for k in 'hkl']) for r in step07[f['frame']]}
short={53,99,164,568,580}
def complete_rotation(g,y,n,R0):
 e1=R0[0]-n*(R0[0]@n);e1/=max(np.linalg.norm(e1),1e-12);e2=np.cross(n,e1);R=np.stack([e1,e2,n])
 p=(g@R.T)[:,:2];pc=p-p.mean(axis=0);yc=y-y.mean(axis=0);u,_,vt=np.linalg.svd(pc.T@yc);A=u@vt
 if np.linalg.det(A)<0:u[:,-1]*=-1;A=u@vt
 R[:2]=A.T@R[:2];o=np.clip(np.mean(y-(g@R.T)[:,:2],axis=0),-4.,4.)
 return R,o
def worker(i):
 name=fs[i-1]['frame'];rr=all_spots[name];n=len(rr);meta=dict(frame=i,n=n,prior_candidate=int(i in candidates),status='not_evaluable',reason='')
 if n<9:meta['reason']='fewer than 9 real accepted vertices';return meta,[]
 mo=calm[fold.get(i,i%5)]
 xy=np.array([[float(s['x_refined_px']),-float(s['y_refined_px'])] for s in rr]);beam=np.array([float(fs[i-1]['center_x_px']),-float(fs[i-1]['center_y_px'])]);q=xy-beam;p=xy-[255.5,-255.5];q=(q+features(q,p)@np.array(mo['theta']))@mat(mo['x']).T
 w=np.array([[float(s['sigma_x_px']),float(s['sigma_y_px'])] for s in rr]);w=np.sqrt(1+(np.where(np.isfinite(w),w,.35)/.35)**2);snr=np.array([float(s['snr']) for s in rr])
 group=list(range(n));oh=old[i]
 def root(j):
  while group[j]!=j:j=group[j]
  return j
 def union(j,k):group[root(j)]=root(k)
 for j in range(n):
  for k in range(j):
   sj,sk=rr[j]['spot_id'],rr[k]['spot_id']
   if sj in oh and sk in oh and orbit(oh[sj])==orbit(oh[sk]):union(j,k)
   if np.linalg.norm(xy[j]+xy[k]-2*beam)<5:union(j,k)
 group=np.array([root(j) for j in range(n)]);gu=np.unique(group)
 if len(gu)<6:meta['reason']='fewer than six independent grouping blocks';return meta,[]
 seeds=[3011]+([4093,5209,6217,7219,8219,9211,10211,11219,12211] if i in short else [])
 out=[]
 for seed in seeds:
  order=np.random.default_rng(seed+i).permutation(gu);te=np.flatnonzero(np.isin(group,order[:max(3,len(gu)//3)]));tr=np.flatnonzero(~np.isin(group,order[:max(3,len(gu)//3)]))
  if len(tr)<6 or len(te)<3:continue
  try:best,alt,_=idx.index(q[tr]*cal,snr[tr])
  except (ValueError,RuntimeError,IndexError,np.linalg.LinAlgError):best=alt=None
  # same search for both, all output rows even when search/graph cannot form pair
  blank=dict(frame=i,seed=seed,n=n,train=len(tr),test=len(te),train_matches=0,test_matches=0,test_penalized_rms=1.75,paired_matches=0,alignment='',delta_old_B_minus_A='',test_A='',test_B='',status='no_orientation')
  if best is None:
   out.extend(dict(method=m,**blank) for m in ('position','graph'));continue
  R,o,h,pred,e,v=best
  if alt is None:
   ha,pa,ea,va=idx.assign(R,o,q[te]*cal)
   row=dict(blank);row.update(train_matches=int(v.sum()),test_matches=int(va.sum()),test_penalized_rms=float(np.sqrt(np.mean(np.where(va,ea**2,1.75**2)))),status='one_orientation_only')
   out.extend([dict(method='position',**row),dict(method='graph',**row)]);continue
  R2,o2,h2,p2,e2,v2=alt;models=[(R,o),(R2,o2)];paired_train=v&v2&np.all(h2==h@T.T,axis=1);graph_models=None
  if paired_train.sum()>=5 and np.linalg.matrix_rank(h[paired_train]-h[paired_train].mean(axis=0))>=2:
   yt=q[tr][paired_train];wt=w[tr][paired_train];E=edges(yt,wt);graph_models=[]
   for b,(R0,_) in enumerate(models):
    g=(h if b==0 else h2)[paired_train]@B.T/cal
    seeds0=[R0,models[1-b][0]@(U if b==0 else U.T)]
    normal=graph_fit(g,yt,wt,seeds0,E)
    Rg,og=complete_rotation(g,yt,normal,R0);graph_models.append((Rg,og*cal))
  for method,ms in [('position',models),('graph',graph_models or models)]:
   train=[];test=[]
   for rv,ov in ms:
    train.append(idx.assign(rv,ov,q[tr]*cal));test.append(idx.assign(rv,ov,q[te]*cal))
   # choose the best branch by train coverage + residual, never test.
   scores=[(int(z[3].sum()),-float(np.mean(z[2][z[3]]**2)) if z[3].any() else -999) for z in train];ib=max(range(2),key=lambda b:scores[b])
   ha,pa,ea,va=test[0];hb,pb,eb,vb=test[1];pairte=va&vb&np.all(hb==ha@T.T,axis=1);d=eb[pairte]**2-ea[pairte]**2;he,pe,ee,ve=test[ib]
   shared=[(ha[k],oh[rr[j]['spot_id']]) for k,j in enumerate(te) if pairte[k] and rr[j]['spot_id'] in oh]
   syms=[np.eye(3,dtype=int),np.diag([-1,1,-1]),-np.eye(3,dtype=int),np.diag([1,-1,1])]
   na=max((sum(np.array_equal(a,b@S.T) for a,b in shared) for S in syms),default=0);nb=max((sum(np.array_equal(a,b@T.T@S.T) for a,b in shared) for S in syms),default=0)
   align='A' if na>nb and na>=max(3,.7*len(shared)) else 'B' if nb>na and nb>=max(3,.7*len(shared)) else ''
   out.append(dict(frame=i,seed=seed,n=n,train=len(tr),test=len(te),method=method,train_matches=scores[ib][0],test_matches=int(ve.sum()),test_penalized_rms=float(np.sqrt(np.mean(np.where(ve,ee**2,1.75**2)))),paired_matches=int(pairte.sum()),alignment=align,delta_old_B_minus_A=float(d.sum())*(1 if align=='A' else -1) if align else '',test_A=int(va.sum() if align=='A' else vb.sum()) if align else '',test_B=int(vb.sum() if align=='A' else va.sum()) if align else '',status='graph_fitted' if method=='graph' and graph_models else 'graph_fallback' if method=='graph' else 'position_fitted'))
 meta['status']='evaluated' if out else 'not_evaluable';meta['reason']='' if out else 'insufficient train/test group split';return meta,out
if __name__=='__main__':
 t=time.time();meta=[];out=[];cache=P/'blind_checkpoints';cache.mkdir(exist_ok=True)
 with ProcessPoolExecutor(max_workers=8) as ex:
  fu={ex.submit(worker,i):i for i in range(1,665)}
  for f in as_completed(fu):
   i=fu[f];m,r=f.result();meta.append(m);out.extend(r)
   (cache/f'{i}.json').write_text(json.dumps([m,r]))
   if len(meta)%50==0 or len(meta)==664:print('blind',len(meta),'/664',round(time.time()-t,1),'s',flush=True)
 write(P/'blind_frame_audit.csv',meta);write(P/'blind_tests.csv',out);print('runs',len(out),flush=True)
