import csv,json,zipfile,sys,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
D=Path('actual_diagnostic')
def read(n):return list(csv.DictReader((D/n).open(encoding='utf-8-sig',newline='')))
fs=read('frames.csv');rf={(r['frame'],r['spot_id']):r for r in read('step04/refined_spots.csv') if r['accepted']=='1'}
ori={r['frame']:r for r in read('step07/frame_orientation.csv')}
audit=read('step18/expanded_observation_audit.csv')
with zipfile.ZipFile('inputs/Aspirin_Hackathon_Step02.zip') as z:meta=json.loads(z.read('results/step02/reciprocal_summary.json'))
B=np.array(meta['reciprocal_basis_columns_A^-1']);cal=float(meta['calibration_A^-1_per_px'])
T=np.array([[0,0,1],[0,-1,0],[1,0,0]])
u,_,vt=np.linalg.svd(B@T@np.linalg.inv(B));U=u@vt
R0=128.
def features(q,p):
 x=p/R0;a,b=x.T
 v=R0*np.stack([a*a,a*b,b*b,a*a*a,a*a*b,a*b*b,b*b*b],axis=-1);z=np.zeros_like(v)
 poly=np.concatenate([np.stack([v,z],axis=1),np.stack([z,v],axis=1)],axis=2)
 rad=q*np.sum(q*q,axis=1)[:,None]/R0**2
 return np.concatenate([poly,rad[:,:,None]],axis=-1)
def orbit(h):
 h=tuple(h);t=(h[2],-h[1],h[0]);return min(h,t,tuple(-x for x in h),tuple(-x for x in t))
rows=defaultdict(list)
for r in audit:
 if r['source']=='original' and r['geometry_B_pass']=='1':rows[int(r['frame'])].append(r)
data=[]
for i,rr in rows.items():
 if len(rr)<8:continue
 f=fs[i-1];h=np.array([[int(r[k+'_A']) for k in 'hkl'] for r in rr])
 xy=np.array([[float(r['x_px']),-float(r['y_px'])] for r in rr]);beam=np.array([float(f['center_x_px']),-float(f['center_y_px'])]);q=xy-beam;p=xy-[255.5,-255.5]
 H=np.c_[np.ones(len(h)),h];W,s,_=np.linalg.svd(H,full_matrices=False);rank=(s>s[0]*1e-9).sum();W=W[:,:rank]
 phi=features(q,p)
 e=q-W@(W.T@q);dp=phi.reshape(len(h),-1);Z=(dp-W@(W.T@dp)).reshape(len(h),2,-1)
 ra=np.array(json.loads(ori[f['frame']]['orientation_A_crystal_to_lab']));rb=np.array(json.loads(ori[f['frame']]['orientation_B_crystal_to_lab']))
 # Local symmetric seeds: R_A and R_B mapped back to A; mapping U proper.
 groups=sorted({orbit(a) for a in h})
 data.append(dict(frame=i,h=h,q=q,phi=phi,efree=e,Z=Z,gs=[h@B.T/cal,(h@T.T)@B.T/cal],
                  ra=ra,rb=rb,groups=groups,orbits=[orbit(a) for a in h]))
print('profiles',len(data),'observations',sum(len(r['h']) for r in data),flush=True)
rng=np.random.default_rng(20261216);order=rng.permutation(len(data));fold={data[j]['frame']:i%5 for i,j in enumerate(order)}
def distortion(train):
 x=np.concatenate([r['Z'].reshape(-1,15) for r in train]);y=np.concatenate([r['efree'].ravel() for r in train])
 return least_squares(lambda a:y+x@a,np.zeros(15),jac=lambda _:x,loss='soft_l1',f_scale=.35,bounds=(-.025,.025)).x
def correction(r,theta):return r['q']+r['phi']@theta
def mat(x):return np.array([[1+x[0],x[2]],[x[2],1+x[1]]])
def rot_jac(g):
 # d(Rg)/d small lab-frame rotation = e_k x Rg.
 x,y,z=g.T;j=np.zeros((len(g),2,3));j[:,0,1]=z;j[:,0,2]=-y;j[:,1,0]=-z;j[:,1,2]=x
 return j
def fit_rot(g,y,seed,maxit=28,robust=True):
    R=seed.copy();o=np.mean(y-(g@R.T)[:,:2],axis=0)
    rock=np.sin(np.deg2rad(1.));margin=.012/cal;k=.5*.025079*cal;gw=12.
    def pieces(R,o):
        lab=g@R.T;e=y-lab[:,:2]-o;ss=np.sum(e*e,axis=1)
        rad=np.linalg.norm(lab[:,:2],axis=1)
        a=lab[:,2]+k*rad*rad
        gap=abs(a)-rock*rad-margin
        z=np.maximum(gap,0.)
        loss=(np.sum(2*.75**2*(np.sqrt(1+ss/.75**2)-1)) if robust else np.sum(ss))+gw*gw*np.sum(z*z)
        return lab,e,ss,rad,a,gap,loss
    for it in range(maxit):
        lab,e,ss,rad,a,gap,loss=pieces(R,o)
        w=(1+ss/.75**2)**(-.25) if robust else np.ones(len(g))
        Jrot=rot_jac(lab)
        J=np.concatenate([Jrot,np.broadcast_to(np.eye(2),(len(g),2,2))],axis=-1)
        A=(J*w[:,None,None]).reshape(-1,5);v=(e*w[:,None]).ravel()
        dz=np.c_[lab[:,1],-lab[:,0],np.zeros(len(g))]
        dr=(lab[:,:2,None]*Jrot).sum(axis=1)/np.maximum(rad[:,None],1e-12)
        dgap=np.sign(a[:,None])*(dz+2*k*rad[:,None]*dr)-rock*dr
        # Include nearly active constraints to damp boundary crossings.
        active=gap>-.03
        if active.any():
            G=np.c_[dgap[active],np.zeros((active.sum(),2))]
            A=np.vstack([A,gw*G]);v=np.r_[v,-gw*np.maximum(gap[active],0)]
        dx=np.linalg.lstsq(A,v,rcond=1e-8)[0]
        norm=np.linalg.norm(dx[:3]);dx[:3]*=min(1,.015/max(norm,1e-12))
        best=None
        for st in (1.,.5,.25,.125,.0625,.03125):
            Rnew=Rotation.from_rotvec(dx[:3]*st).as_matrix()@R;onew=o+dx[3:]*st
            if pieces(Rnew,onew)[-1]<=loss+1e-10:
                best=(Rnew,onew);break
        if best is None:break
        R,o=best
        if np.linalg.norm(dx[:3])*st<1e-7 and np.linalg.norm(dx[3:])*st<1e-5:break
    lab,e,ss,rad,a,gap,loss=pieces(R,o)
    return R,o,loss,e,lab

def pair(r,y,subset=None,robust=True,double=False):
 if subset is None:subset=np.ones(len(y),bool)
 out=[]
 for b in range(2):
  seeds=([r['ra'],r['rb']@U] if b==0 else [r['rb'],r['ra']@U.T])
  if not double:seeds=seeds[:1]
  f=min([fit_rot(r['gs'][b][subset],y[subset],s,robust=robust) for s in seeds],key=lambda f:f[2])
  out.append(f)
 return out
def fit_cal(train,theta,its=7,x_init=None):
 # Common inverse linear transform; per-frame rotations/translations profiled
 # as nuisance parameters. Linearized update, then exact rotation refit.
 x=np.array(x_init if x_init is not None else [-.007,-.006,-.0015])
 for it in range(its):
  G=[];E=[]
  for r in train:
   q=correction(r,theta);y=q@mat(x).T
   fa,fb=pair(r,y,robust=True);f=fa if fa[2]<fb[2] else fb
   R,o,loss,e,lab=f
   w=(1+np.sum(e*e,axis=1)/.75**2)**(-.25)
   A=np.concatenate([rot_jac(lab),np.broadcast_to(np.eye(2),(len(y),2,2))],axis=-1)
   Z=np.zeros((len(y),2,3));Z[:,0,0]=q[:,0];Z[:,1,1]=q[:,1];Z[:,0,2]=q[:,1];Z[:,1,2]=q[:,0]
   A=(A*w[:,None,None]).reshape(-1,5);Z=(Z*w[:,None,None]).reshape(-1,3);e=(e*w[:,None]).ravel()
   rad=np.linalg.norm(lab[:,:2],axis=1);rock=np.sin(np.deg2rad(1.));margin=.012/cal;kap=.5*.025079*cal
   zz=lab[:,2]+kap*rad*rad;gap=abs(zz)-rock*rad-margin
   jrot=rot_jac(lab);dr=(lab[:,:2,None]*jrot).sum(axis=1)/np.maximum(rad[:,None],1e-12)
   dz=np.c_[lab[:,1],-lab[:,0],np.zeros(len(lab))];dgap=np.sign(zz[:,None])*(dz+2*kap*rad[:,None]*dr)-rock*dr
   active=gap>-.03
   if active.any():
    # Gate depends on orientation only, not detector inverse-transform parameters.
    A=np.vstack([A,12*np.c_[dgap[active],np.zeros((active.sum(),2))]])
    Z=np.vstack([Z,np.zeros((active.sum(),3))]);e=np.r_[e,-12*np.maximum(gap[active],0)]
   pinv=np.linalg.pinv(A,rcond=1e-7);G.append(Z-A@(pinv@Z));E.append(e-A@(pinv@e))
  Z=np.concatenate(G);e=np.concatenate(E);dx=-np.linalg.lstsq(Z,e,rcond=1e-8)[0]
  x=np.clip(x+np.clip(dx,-.004,.004),-.03,.03)
  if np.linalg.norm(dx)<2e-6:break
 return x
def holdout(r,y,robust=True):
    n=len(y);groups=r['groups']
    if len(groups)<5:return None
    # Split grouped Friedel/pseudo-orbit members together, to avoid leakage.
    # Deterministic random assignment based on frame ID.
    rng=np.random.default_rng(2000+r['frame']);order=rng.permutation(len(groups));folds={groups[j]:k%4 for k,j in enumerate(order)}
    errs=np.full((n,2),np.nan);physical=np.zeros((n,2),bool)
    for k in range(4):
        test=np.array([folds[t]==k for t in r['orbits']]);train=~test
        if sum(train)<6 or not test.any():continue
        fits=pair(r,y,train,robust=robust,double=True)
        for b,f in enumerate(fits):
            R,o,*_=f;e=y[test]-(r['gs'][b][test]@R.T)[:,:2]-o
            errs[test,b]=np.sum(e*e,axis=1)
            lab=r['gs'][b][test]@R.T;rad=np.linalg.norm(lab[:,:2],axis=1)*cal
            physical[test,b]=abs(lab[:,2]*cal+.5*.025079*rad**2)<=np.sin(np.deg2rad(1))*rad+.012
    if not np.isfinite(errs).all():return None
    return errs,physical
summary=[];details=[]
for k in range(5):
    tr=[r for r in data if fold[r['frame']]!=k];te=[r for r in data if fold[r['frame']]==k]
    theta=distortion(tr);x=fit_cal(tr,theta)
    print('fold',k,'train',len(tr),'test',len(te),'linear inverse',x,'radial',theta[-1],flush=True)
    for r in te:
        q0=r['q'];q=correction(r,theta);y=q@mat(x).T
        es0=holdout(r,q0);es=holdout(r,y)
        if es0 is None or es is None:continue
        es0,gate0=es0;es,gate=es
        d=es[:,1]-es[:,0];mean0=np.mean(es0,axis=0);mean=np.mean(es,axis=0)
        gds=np.array([sum(d[i] for i,ori in enumerate(r['orbits']) if ori==group) for group in r['groups']])
        boot=np.random.default_rng(3000+r['frame']).choice(gds,(2000,len(gds)),replace=True).sum(axis=1)
        # Conditional interval only; not a formally valid p-value.
        lo,hi=np.percentile(boot,[2.5,97.5])
        details.append(dict(frame=r['frame'],fold=k,n=len(q),ngroups=len(gds),rms_A0=np.sqrt(mean0[0]),rms_B0=np.sqrt(mean0[1]),rms_A=np.sqrt(mean[0]),rms_B=np.sqrt(mean[1]),delta_sum=float(d.sum()),delta_ci_lo=lo,delta_ci_hi=hi,
                            # actual conditional standardized signal, using pooled held-out residual per coordinate.
                            gate_A=float(np.mean(gate[:,0])),gate_B=float(np.mean(gate[:,1])),pass_A=float(np.mean(es[:,0]<1.75**2)),pass_B=float(np.mean(es[:,1]<1.75**2)),noise_px=np.sqrt(np.min(mean)/2),score_delta=float(d.sum()/max(.35**2,np.min(mean)/2))))
    summary.append(dict(fold=k,x=x.tolist(),theta=theta.tolist()))
p=Path('actual_constrained_results.csv')
with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
Path('actual_constrained_cal.json').write_text(json.dumps(summary,indent=2))
print('n evaluated',len(details))
for f in ('rms_A0','rms_B0','rms_A','rms_B','delta_sum','noise_px','score_delta'):
 print(f,np.percentile([r[f] for r in details],[0,10,25,50,75,90,95,100]))
pref=[r for r in details if r['delta_ci_lo']>0 or r['delta_ci_hi']<0]
print('conditional orbit bootstrap interval excludes 0:',len(pref),'A',sum(r['delta_ci_lo']>0 for r in pref),'B',sum(r['delta_ci_hi']<0 for r in pref))
print('conditional strong standardized score >9 + CI:',[(r['frame'],r['score_delta'],r['delta_ci_lo'],r['delta_ci_hi']) for r in pref if abs(r['score_delta'])>9])
