"""Synthetic controls and calibration stress for Step20.
Exact metric null plus known-truth simulations on actual reciprocal-vector templates.
These are conditional geometry controls, not full PED/dynamical simulations."""
import evaluate as ev
from evaluate import *
from scipy.spatial.transform import Rotation
DIRECT=np.linalg.inv(B).T;DIRECT[:,2]*=np.linalg.norm(DIRECT[:,0])/np.linalg.norm(DIRECT[:,2]);BEQ=np.linalg.inv(DIRECT).T
u,_,vt=np.linalg.svd(BEQ@T@np.linalg.inv(BEQ));UEQ=u@vt
assert np.allclose((BEQ@T).T@(BEQ@T),BEQ.T@BEQ,atol=1e-12)
assert np.linalg.det(UEQ)>0
eligible=[i for i in selected if i in profiles and usable(profiles[i]) and i not in PILOT]
rng=np.random.default_rng(205900)
templates=[]
for rank in (2,3):
 pool=[i for i in eligible if np.linalg.matrix_rank(profiles[i]['h']-profiles[i]['h'].mean(axis=0))==rank]
 templates.extend(map(int,rng.choice(pool,min(20,len(pool)),replace=False)))
def geometry(r,method='consensus'):
 i=r['frame'];q,p=raw_xy(r,method);f=fs[i-1];beam=np.array([float(f['center_x_px']),-float(f['center_y_px'])]);mo=calmodels[fold[i]];th=np.array(mo['theta']);x=np.array(mo['x']);y=(q+features(q,p)@th)@mat(x).T
 return q,y,beam,th,x
def inverse(y,beam,th,x):
 target=y@np.linalg.inv(mat(x)).T;q=target.copy()
 for _ in range(15):q=target-features(q,q+beam-[255.5,-255.5])@th
 return q
def null_worker(i):
 r=profiles[i];q,y,beam,th,x=geometry(r);s=dict(r)
 s['gs']=[r['h']@BEQ.T/cal,(r['h']@T.T)@BEQ.T/cal];s['ra']=r['ra'];s['rb']=r['ra']@UEQ.T
 old=ev.U;ev.U=UEQ
 try:z=cv(s,y,2000)
 finally:ev.U=old
 if z is None:return dict(frame=i,status='not_evaluable',delta_sse_px2='',abs_delta='')
 return dict(frame=i,status='null',delta_sse_px2=z['d'],abs_delta=abs(z['d']))
def synthetic_worker(i):
 r=profiles[i];q,y,beam,th,x=geometry(r);n=len(y);rg=np.random.default_rng(820000+i)
 fitv=pair(r,y,robust=True,double=True)
 # remove any affine/branch assignment signal before using empirical residuals
 H=np.c_[np.ones(n),r['h']];res=y-H@np.linalg.lstsq(H,y,rcond=None)[0];rm=float(np.sqrt(np.mean((res**2).sum(axis=1))))
 target=min(np.sqrt(np.mean((f[3]**2).sum(axis=1))) for f in fitv);res*=max(.5,min(3,target/max(rm,.05)))
 signs={g:rg.choice([-1.,1.]) for g in r['groups']};rn=res*np.array([signs[g] for g in r['orbits']])[:,None]
 # same noise realization across A and B for paired truth balance.
 ideal=rg.normal(0,.15,(n,2));dvec=rg.choice([-1.,1.],3)*np.array([.003,.003,.002])
 out=[]
 for b,branch in enumerate('AB'):
  R,o,*_=fitv[b];lab=r['gs'][b]@R.T;rad=np.linalg.norm(lab[:,:2],axis=1)*cal;true_gate=float(np.mean(np.abs(lab[:,2]*cal+.5*.025079*rad**2)<=np.sin(np.deg2rad(1))*rad+.012))
  for mode,err in [('ideal_0.15px',ideal),('empirical_plus_calibration_stress',rn)]:
   yn=lab[:,:2]+o+err
   raw=inverse(yn,beam,th,x)
   if mode!='ideal_0.15px':raw=raw@mat(dvec).T
   corrected=(raw+features(raw,raw+beam-[255.5,-255.5])@th)@mat(x).T
   rr,v=run_protocol(r,[('nominal',raw),('crossfit',corrected)])
   out.append(dict(frame=i,rank=np.linalg.matrix_rank(r['h']-r['h'].mean(axis=0)),n=n,truth=branch,mode=mode,truth_gate=true_gate,noise_rms_px=float(np.sqrt(np.mean(np.sum(err**2,axis=1)))),verdict=v,outcome='correct' if v==branch else 'wrong' if v in ('A','B') else v,tests=len(rr)))
 return out
def stress_worker(i):
 r=profiles[i];q,y,beam,th,x=geometry(r);out=[]
 # independently stress shared scale/anisotropy/shear and radial correction.
 pert=[('x+',np.array([.003,0,0]),0),('x-',np.array([-.003,0,0]),0),('y+',np.array([0,.003,0]),0),('y-',np.array([0,-.003,0]),0),('shear+',np.array([0,0,.002]),0),('shear-',np.array([0,0,-.002]),0),('radial+',np.zeros(3),.002),('radial-',np.zeros(3),-.002)]
 for label,dx,dr in pert:
  theta=th.copy();theta[-1]+=dr
  yy=(q+features(q,q+beam-[255.5,-255.5])@theta)@mat(x+dx).T
  for seed in SEEDS[:3]:
   z=cv(r,yy,seed)
   if z is not None:out.append(dict(frame=i,calibration=label,seed=seed,**z))
 return out
if __name__=='__main__':
 t=time.time();null=[];synth=[];stress=[];screen=list(csv.DictReader(open('batch20/frame_screen.csv')));short=[int(r['frame']) for r in screen if r['consensus'] in ('A','B') or r['original'] in ('A','B')]
 print('templates',templates,'shortlist',short,flush=True)
 with ProcessPoolExecutor(max_workers=7) as ex:
  fut={ex.submit(null_worker,i):'null' for i in eligible}
  fut.update({ex.submit(synthetic_worker,i):'synthetic' for i in templates});fut.update({ex.submit(stress_worker,i):'stress' for i in short})
  cnt=0
  for f in as_completed(fut):
   typ=fut[f];v=f.result()
   if typ=='null':null.append(v)
   elif typ=='synthetic':synth.extend(v)
   else:stress.extend(v)
   cnt+=1
   if cnt%20==0 or cnt==len(fut):print('controls',cnt,'/',len(fut),'seconds',round(time.time()-t,1),flush=True)
 write('batch20/exact_null.csv',sorted(null,key=lambda r:r['frame']));write('batch20/synthetic_controls.csv',sorted(synth,key=lambda r:(r['frame'],r['truth'],r['mode'])));write('batch20/calibration_stress.csv',sorted(stress,key=lambda r:(r['frame'],r['calibration'],r['seed'])))
 print('done',len(null),len(synth),len(stress),flush=True)
