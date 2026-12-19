"""Step 28: geometry-conditioned orientation quadrature and thickness integration.
Only exact, previously observed, paired original spots are scored. Internal beam
channels are not observations. This is a conditional sensitivity model, not a
calibrated probability of correct indexing.
"""
import os,sys,time,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp
sys.path[:0]=['batch24','batch21','batch23']
import dynamical as d
g=d.g
O=Path('batch28');P=O/'templates';P.mkdir(parents=True,exist_ok=True)
PR=pd.read_csv('batch25/frame_results.csv');ANCH=PR[PR.dynamic_robust_preference.isin(['A','B'])].set_index('frame').dynamic_robust_preference.to_dict();ANCH[206]='B'
PREV=set(ANCH)&g.candidates
assert len(PREV)==26 and len(g.candidates)==155
# Use all original paired observations in Step18, exactly joined to reintegrated TIFF.
AUD=pd.DataFrame(g.audit);AUD=AUD[AUD.source.eq('original')].copy()
AUD.frame=AUD.frame.astype(int);AUD.spot_id=AUD.spot_id.astype(int)
OBS=pd.read_csv('batch27/observed_intensities.csv')
OBS=OBS[OBS.quality_pass.eq(1)].set_index(['frame','spot_id'])
TH=np.geomspace(2,120,21)
W3=np.array([1/6,2/3,1/6]);NODE=np.array([(a,b) for a in [-np.sqrt(3),0,np.sqrt(3)] for b in [-np.sqrt(3),0,np.sqrt(3)]])
OW=(W3[:,None]*W3).ravel()
# True point-group equivalents and the A/C exchange form one holdout group.
def orbit(h):
 a,b,c=map(int,h)
 return min((a,b,c),(-a,b,-c),(a,-b,c),(-a,-b,-c),(c,-b,a),(-c,-b,-a),(c,b,a),(-c,b,-a))
def canon(h):
 a,b,c=map(int,h);return min((a,b,c),(-a,b,-c),(a,-b,c),(-a,-b,-c))
def original_count(i):
 t=AUD[AUD.frame.eq(i)]
 return sum(canon([int(v.h_A),int(v.k_A),int(v.l_A)])!=canon([int(v.h_B),int(v.k_B),int(v.l_B)]) for v in t.itertuples())
META={};DATA={}
for i in range(1,665):
 m=dict(frame=i,prior_candidate=int(i in g.candidates),prior_branch=ANCH.get(i,''),pilot=int(i in {53,99}),original_inequivalent=original_count(i),n=0,groups=0,rank=0,reason='')
 META[i]=m
 if i not in g.candidates:m['reason']='outside original cohort';continue
 if i in {53,99}:m['reason']='previous diagnostic pilot';continue
 if i not in g.profiles:m['reason']='insufficient original geometry profile';continue
 r=g.profiles[i]
 # all matched original rows, including equivalent reflections for constraints
 good=[];obs=[]
 for j,(sid,h) in enumerate(zip(r['ids'],r['h'])):
  if (i,int(sid)) not in OBS.index:continue
  v=OBS.loc[(i,int(sid))]
  if isinstance(v,pd.DataFrame):raise RuntimeError('duplicate measurement')
  if tuple(h)!=tuple(int(v[k]) for k in 'hkl'):continue
  good.append(j);obs.append(v)
 h=r['h'][good];groups=sorted(set(map(orbit,h)))
 m.update(n=len(h),groups=len(groups),rank=int(np.linalg.matrix_rank(h-h.mean(axis=0))) if len(h) else 0)
 if len(h)<8 or len(groups)<6 or m['rank']<2:m['reason']='insufficient matched original intensity or orbit/rank';continue
 if not np.any([canon(k)!=canon(k@g.T.T) for k in h]):m['reason']='no inequivalent pair';continue
 x=pd.DataFrame(obs); assert np.all(x.intensity_counts>0)
 DATA[i]=dict(r=r,good=good,h=h,I=x.intensity_counts.to_numpy(),alt=x.large_aperture_counts.to_numpy(),model=x.model_counts.to_numpy(),rel=x.sigma_bg_counts.to_numpy()/x.intensity_counts.to_numpy(),groups=groups,orbits=list(map(orbit,h)),spot_ids=[int(r['ids'][j]) for j in good])
print('candidate data',len(DATA),'prior controls',len(set(DATA)&PREV), 'pending',len(set(DATA)-PREV),'original count',sum(m['original_inequivalent'] for m in META.values()),flush=True)
assert sum(m['original_inequivalent'] for m in META.values())==1890
def orientation(i,nominal=False):
 a=DATA[i];r=a['r'];y=r['q'] if nominal else g.correction(r,r['q'],g.calm[g.fold.get(i,i%5)])
 fit=g.pair(r,y,robust=True,double=True);rots=[];covs=[];rms=[];sigmas=[]
 # Common residual floor for both branches. Empirical model, not known detector variance.
 pool=np.concatenate([f[3].ravel() for f in fit]);sigma=max(.35,1.4826*np.median(abs(pool-np.median(pool))))
 for b,(R,o,loss,e,lab) in enumerate(fit):
  J=g.rot_jac(lab).reshape(-1,3)
  # Eliminate translation and in-plane azimuth. Use actual centroid scatter and
  # a weak angular prior to regularize nearly planar, underdetermined patterns.
  J=J.reshape(-1,2,3);J=J-J.mean(axis=0)
  w=(sigma*r['weights']).ravel();J=J.reshape(-1,3)/w[:,None]
  C=np.linalg.inv(J.T@J+np.diag(1/np.deg2rad([.75,.75,.35])**2))
  C=C[:2,:2]+np.eye(2)*np.deg2rad(.12)**2
  rots.append(R);covs.append(C);rms.append(float(np.sqrt(np.mean(np.sum(e*e,axis=1)))));sigmas.append(np.rad2deg(np.sqrt(np.linalg.eigvalsh(C))))
 return np.array(rots),np.array(covs),np.array(rms),np.array(sigmas),sigma
def simulate(i,mode='base'):
 a=DATA[i];h=a['h'];n=len(h);R,C,rms,sig,sigma=orientation(i,mode=='nominal')
 if mode=='base':cap,nphi,angle,mult=144,48,1.,1.
 elif mode=='dense':cap,nphi,angle,mult=256,96,1.,1.
 elif mode=='wide':cap,nphi,angle,mult=192,72,1.,2.
 elif mode=='low':cap,nphi,angle,mult=192,72,.8,1.
 elif mode=='high':cap,nphi,angle,mult=192,72,1.2,1.
 elif mode=='nominal':cap,nphi,angle,mult=192,72,1.,1.
 else:raise ValueError(mode)
 out=np.zeros((2,len(NODE),len(TH),n));loss=0
 for b,hh in enumerate([h,h@g.T.T]):
  offsets=NODE@np.linalg.cholesky(C[b]).T*mult
  # Fixed beam selection at nominal R; expanded caps test finite-basis sensitivity.
  H=d.beamset(hh,R[b],cap)
  for k,off in enumerate(offsets):
   RR=Rotation.from_rotvec(np.r_[off,0.]).as_matrix()@R[b]
   xyz,V=d.matrix(H,RR)
   p,err=d.ped(xyz,V,angle,nphi,TH);out[b,k]=p[:,1:n+1];loss=max(loss,err)
 np.savez_compressed(P/f'{mode}_{i}.npz',h=h,pred=out,rms=rms,sig=sig,sigma=sigma,flux=loss,R=R,C=C)
 return i,loss
def batch(ids,mode):
 t=time.time();ids=[i for i in ids if not (P/f'{mode}_{i}.npz').exists()]
 print(mode,'simulate',len(ids),flush=True)
 with ProcessPoolExecutor(max_workers=min(7,max(1,len(ids))),initializer=d.precompute if os.name=='nt' else None) as ex:
  f={ex.submit(simulate,i,mode):i for i in ids}
  for j,v in enumerate(as_completed(f),1):
   i,loss=v.result()
   if j%10==0 or j==len(ids):print(mode,j,'/',len(ids),'elapsed',round(time.time()-t,1),flush=True)
if __name__=='__main__':
 print(d.precompute(),d.tests(),flush=True)
 pd.DataFrame(META.values()).to_csv(O/'all_664_audit.csv',index=False)
 batch(sorted(DATA),'base')
