"""Reciprocal distance-graph experiment; paired HKL conditional, no synthetic vertices.
Distance covariance whitened by Jacobian projection; only reserved vertices form test edges."""
import csv,json,time,math
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
exec(open('actual_constrained_test.py').read().split('summary=[];details=[]')[0])
P=Path('batch21');PILOT={53,99};calm=json.load(open('batch20/calibrations.json'));candidates={int(r['frame']) for r in read('step19/frame_metric_evidence.csv') if r['reason']!='outside candidate set'}
all_spots=defaultdict(list)
for (f,j),s in rf.items():all_spots[f].append(s)
step07=defaultdict(list)
for s in read('step07/orientation_spots.csv'):
 if s['B_passes_gate']=='1':step07[s['frame']].append(s)
rescue=defaultdict(list)
for s in audit:
 if s['source']=='pattern_rescued' and s['geometry_B_pass']=='1':rescue[int(s['frame'])].append(s)
profiles={};metadata={}
def procrustes(g,q):
 a=g-g.mean(axis=0);z=np.c_[q-q.mean(axis=0),np.zeros(len(q))];u,_,vt=np.linalg.svd(a.T@z);M=u@vt
 if np.linalg.det(M)<0:u[:,-1]*=-1;M=u@vt
 return M.T
for i,f in enumerate(fs,1):
 name=f['frame'];status=ori[name]['status'];source='original_step18' if status=='candidate_indexed' else 'pattern_rescued' if i in rescue else 'provisional_step07';rr=rows[i] if source=='original_step18' else rescue[i] if source=='pattern_rescued' else step07[name]
 # Deduplicate by spot ID and A HKL. The same original spots feed both methods.
 seen=set();hs=set();clean=[]
 for z in rr:
  j=z['spot_id'];h=tuple(int(z[k+'_A']) for k in 'hkl');hb=tuple(int(z[k+'_B']) for k in 'hkl')
  if j in seen or h in hs or hb!=(h[2],-h[1],h[0]) or (name,j) not in rf:continue
  seen.add(j);hs.add(h);clean.append((j,h))
 n=len(clean);meta=dict(frame=i,filename=name,prior_status=status,prior_candidate=int(i in candidates),source=source,n_accepted=len(all_spots[name]),paired=n,groups=0,rank=0,reason='')
 metadata[i]=meta
 if n<8:meta['reason']='fewer than 8 observed paired HKL';continue
 h=np.array([t[1] for t in clean]);rank=np.linalg.matrix_rank(h-h.mean(axis=0));orbits=[orbit(k) for k in h];groups=sorted(set(orbits));meta.update(rank=int(rank),groups=len(groups))
 if rank<2 or len(groups)<5:meta['reason']='insufficient reciprocal rank or orbit groups';continue
 beam=np.array([float(f['center_x_px']),-float(f['center_y_px'])]);xy=np.array([[float(rf[name,j]['x_refined_px']),-float(rf[name,j]['y_refined_px'])] for j,_ in clean]);q=xy-beam
 gs=[h@B.T/cal,(h@T.T)@B.T/cal]
 if source=='pattern_rescued':
  ra=procrustes(gs[0],q);rb=procrustes(gs[1],q)
 else:
  try:ra=np.array(json.loads(ori[name]['orientation_A_crystal_to_lab']));rb=np.array(json.loads(ori[name]['orientation_B_crystal_to_lab']))
  except (ValueError,TypeError):meta['reason']='no orientation seed';continue
  if ra.shape!=(3,3) or rb.shape!=(3,3):meta['reason']='no orientation seed';continue
 sig=np.array([[float(rf[name,j]['sigma_x_px']),float(rf[name,j]['sigma_y_px'])] for j,_ in clean])
 sig=np.where(np.isfinite(sig),sig,.35)
 # Scale errors relative to an explicit empirical floor; not a full detector noise model.
 weights=np.sqrt(1+(sig/.35)**2)
 profiles[i]=dict(frame=i,h=h,gs=gs,ra=ra,rb=rb,orbits=orbits,groups=groups,q=q,xy=xy,beam=beam,weights=weights,ids=[j for j,_ in clean])
print('profiles',len(profiles),'accepted pairs',sum(len(r['h']) for r in profiles.values()),flush=True)

def edges(q,w):
 n=len(q);ii,jj=np.triu_indices(n,1);v=q[ii]-q[jj];d=np.linalg.norm(v,axis=1);keep=d>1e-6;ii,jj,d,v=ii[keep],jj[keep],d[keep],v[keep]
 unit=v/d[:,None];J=np.zeros((len(d),2*n));a=np.arange(len(d))
 J[a,2*ii]=unit[:,0];J[a,2*ii+1]=unit[:,1];J[a,2*jj]=-unit[:,0];J[a,2*jj+1]=-unit[:,1];J*=w.ravel()
 # W = (J J^T) pseudoinverse square-root in a compressed basis:
 # W^T W equals truncated generalized inverse. Rank <= 2n-3.
 e,V=np.linalg.eigh(J.T@J);good=e>max(1e-12,e[-1]*.02**2)
 W=(V[:,good].T@J.T)/e[good,None]
 return dict(i=ii,j=jj,d=d,W=W,V=V[:,good],J=J,rank=int(good.sum()),edges=len(d))
def anchored_edges(y,w,tr):
 # Conditional distance residuals: remove linearized information already
 # contained in train-only edges before whitening test-connected edges.
 E=edges(y,w);tt=tr[E['i']]&tr[E['j']];JJ=E['J'];J0=JJ[tt];J1=JJ[~tt]
 if len(J0)==0 or len(J1)==0:return None
 e,V=np.linalg.eigh(J0.T@J0);good=e>max(1e-12,e[-1]*.02**2);V0=V[:,good]
 W0=(V0.T@J0.T)/e[good,None];C=J1@V0@W0
 Z=J1-(J1@V0)@V0.T
 e,V=np.linalg.eigh(Z.T@Z);good=e>max(1e-12,e[-1]*.02**2);W=(V[:,good].T@Z.T)/e[good,None]
 return dict(i=E['i'],j=E['j'],d=E['d'],tt=tt,C=C,W=W,rank=int(good.sum()),edges=len(J1))
def anchor_res(g,n,F):
 r=projected_distance(g,n,F)-F['d'];return F['W']@(r[~F['tt']]-F['C']@r[F['tt']])
def projected_distance(g,n,E):
 dg=g[E['i']]-g[E['j']];z=dg@n
 return np.sqrt(np.maximum(np.sum(dg*dg,axis=1)-z*z,1e-12))
def physics(g,n):
 z=g@n;rad=np.sqrt(np.maximum(np.sum(g*g,axis=1)-z*z,0))
 gap=np.abs(z+.5*.025079*cal*rad**2)-np.sin(np.deg2rad(1))*rad-.012/cal
 return gap
def graph_fit(g,y,w,seeds,E):
 # Out-of-plane direction only. Translation and azimuth cancel in distances.
 ans=[]
 for seed in seeds:
  def nvec(t):
   v=np.r_[t,1.];return v@seed/np.linalg.norm(v)
  def f(t):
   n=nvec(t);e=E['W']@(projected_distance(g,n,E)-E['d'])
   # robust training residual (soft L1), quadratic excitation penalty
   a=.75
   robust=np.sign(e)*np.sqrt(2*a*a*np.maximum(np.sqrt(1+(e/a)**2)-1,0))
   return np.r_[robust,12*np.maximum(physics(g,n),0)]
  z=least_squares(f,np.zeros(2),bounds=(-.18,.18),max_nfev=32,ftol=1e-6,xtol=1e-6)
  ans.append((float(np.sum(z.fun**2)),nvec(z.x)))
 return min(ans,key=lambda z:z[0])[1]
def seedpair(r):
 return ([r['ra'],r['rb']@U],[r['rb'],r['ra']@U.T])
def correction(r,q,mo):
 p=q+r['beam']-[255.5,-255.5]
 return (q+features(q,p)@np.array(mo['theta']))@mat(mo['x']).T
def partition(r,seed):
 order=np.random.default_rng(seed+r['frame']).permutation(len(r['groups']));parts={r['groups'][j]:k%3 for k,j in enumerate(order)}
 return [np.array([parts[t]==k for t in r['orbits']]) for k in range(3)]
def compare(r,y,seed,methods=('position','graph')):
 # Same vertices, same grouped partitions. All test edges have BOTH endpoints reserved.
 acc={m:dict(sse=np.zeros(2),ranks=0,points=0,gate=np.zeros(2),fold_delta=[],train_sse=0.,train_rank=0,edges=0,signal2=0.,graph_rank=0,graphedges=0) for m in methods}
 seeds=seedpair(r)
 for te in partition(r,seed):
  tr=~te
  if tr.sum()<6 or te.sum()<2:return None
  E=edges(y[tr],r['weights'][tr]);F=edges(y[te],r['weights'][te])
  if E['rank']<5 or F['rank']<1:return None
  if any(m in methods for m in ('position','position_graph','anchor_position_graph')):
   pf=pair(r,y,tr,robust=True,double=True)
  if any(m.startswith('anchor') for m in methods):
   AF=anchored_edges(y,r['weights'],tr)
   if AF is None or AF['rank']<1:return None
  for m in methods:
   a=acc[m];ss=[];train_ss=[];pr=[]
   for b in range(2):
    gt=r['gs'][b][tr];gv=r['gs'][b][te]
    if m in ('position','position_graph','anchor_position_graph'):
     R,o,*_=pf[b];n=R[2]
    else:n=graph_fit(gt,y[tr],r['weights'][tr],seeds[b],E)
    if m=='position':
     ep=(y[te]-(gv@R.T)[:,:2]-o)/r['weights'][te]
     et=(y[tr]-(gt@R.T)[:,:2]-o)/r['weights'][tr]
     ss.append(float(np.sum(ep**2)));train_ss.append(float(np.sum(et**2)));pr.append(((gv@R.T)[:,:2]+o).ravel()/r['weights'][te].ravel())
    else:
     dt=projected_distance(gt,n,E);et=E['W']@(dt-E['d'])
     if m.startswith('anchor'):
      ep=anchor_res(r['gs'][b],n,AF);pr.append(ep)
     else:
      dp=projected_distance(gv,n,F);ep=F['W']@(dp-F['d']);pr.append(F['W']@dp)
     ss.append(float(ep@ep));train_ss.append(float(et@et))
    a['gate'][b]+=np.sum(physics(gv,n)<=0)
   rank=2*int(te.sum()) if m=='position' else AF['rank'] if m.startswith('anchor') else F['rank'];trank=max(1,2*int(tr.sum())-5) if m=='position' else max(1,E['rank']-2)
   a['sse']+=ss;a['train_sse']+=sum(train_ss)/2;a['train_rank']+=trank;a['rank']=rank;a['ranks']+=rank;a['points']+=int(te.sum());a['fold_delta'].append(ss[1]-ss[0]);a['signal2']+=float(np.sum((pr[1]-pr[0])**2));a['edges']+=AF['edges'] if m.startswith('anchor') else F['edges'];a['graph_rank']+=AF['rank'] if m.startswith('anchor') else F['rank']
 out={}
 for m,a in acc.items():
  # Both branches share a variance estimate; rank counts independent linearized
  # distance modes, never number of pair edges. Scale also includes train misfit.
  var=max(.35**2,a['train_sse']/a['train_rank'],float(np.mean(a['sse']))/a['ranks'])
  d=float(a['sse'][1]-a['sse'][0]);rms=np.sqrt(2*a['sse']/a['ranks'])
  out[m]=dict(rms_A=float(rms[0]),rms_B=float(rms[1]),delta=float(d),score=float(d/var),signal_over_noise=float(np.sqrt(a['signal2']/var)),gate_A=float(a['gate'][0]/a['points']),gate_B=float(a['gate'][1]/a['points']),positive_folds=sum(v>0 for v in a['fold_delta']),negative_folds=sum(v<0 for v in a['fold_delta']),rank=int(a['ranks']),graph_rank=int(a['graph_rank']),edges=int(a['edges']),variance=float(var))
 return out
SEEDS=[2000,9000,18000,27000,36000,45000]
def verdict(rr):
 if len(rr)<6:return 'not_evaluable'
 for br,sg in [('A',1),('B',-1)]:
  if all(sg*z['score']>=9 and z['gate_'+br]>=.85 and z['rms_'+br]<=1.25 and z['positive_folds' if br=='A' else 'negative_folds']>=2 for z in rr):return br
 return 'unresolved'
def protocol(r,ys,methods=('anchor_graph','anchor_position_graph')):
 out={m:[] for m in methods}
 for seed in SEEDS:
  for c,y in ys:
   z=compare(r,y,seed,methods)
   if z is None:return out,{m:'not_evaluable' for m in methods}
   for m,v in z.items():out[m].append(dict(seed=seed,calibration=c,**v))
  if seed==SEEDS[2] and all(verdict(z)=='unresolved' for z in out.values()):break
 return out,{m:verdict(z) for m,z in out.items()}
def worker(i):
 if i not in profiles:return i,[],{m:'not_evaluable' for m in ('anchor_graph','anchor_position_graph')}
 r=profiles[i];mo=calm[fold.get(i,i%5)]
 q=r['q'];y=correction(r,q,mo)
 out,st=protocol(r,[('nominal',q),('crossfit',y)])
 return i,[dict(frame=i,method=m,**z) for m,rr in out.items() for z in rr],st
def write(path,rr):
 fields=list(dict.fromkeys(k for r in rr for k in r))
 with open(path,'w',newline='') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rr)
if __name__=='__main__':
 t=time.time();results=[];tests=[]
 with ProcessPoolExecutor(max_workers=8) as ex:
  fut={ex.submit(worker,i):i for i in range(1,665)}
  for f in as_completed(fut):
   i,rr,st=f.result();tests.extend(rr);results.append(dict(**metadata[i],pilot=int(i in PILOT),**st))
   if len(results)%50==0 or len(results)==664:print('anchor benchmark',len(results),'/',664,'sec',round(time.time()-t,1),flush=True)
 results.sort(key=lambda r:r['frame']);write(P/'anchor_frame_screen.csv',results);write(P/'anchor_tests.csv',tests)
 for m in ('anchor_graph','anchor_position_graph'):print(m,[(r['frame'],r[m],r['prior_candidate']) for r in results if r[m] in ('A','B')],flush=True)
