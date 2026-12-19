"""Step 24: truncated, elastic, paraxial many-beam PED sensitivity test.
Not a calibrated full dynamical refinement. See README for conventions.
"""
import os,sys,json,time,zipfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,pandas as pd
from scipy.linalg import eigh
from scipy.constants import h,m_e,e,c
sys.path[:0]=['batch21','batch23']
import graph_eval as g
import structure as st
O=Path('batch24');THICK=np.array([2.,5.,10.,20.,30.,40.,60.,80.,120.])
ATOMS=st.load(g.B);CELL=abs(np.linalg.det(np.linalg.inv(g.B)))
# Fixed nominal 200 kV assumed from microscope model; not stated in datainfo.
VOLT=200000.
def electron(v):
 gamma=1+e*v/(m_e*c*c)
 wavelength=h/np.sqrt(2*m_e*e*v*(1+e*v/(2*m_e*c*c)))*1e10
 return wavelength,gamma
LAM,GAMMA=electron(VOLT)
def complex_F(hkl):
 hkl=np.asarray(hkl,float);gl=np.linalg.norm(hkl@g.B.T,axis=1);s2=(gl/2)**2;F=np.zeros(len(hkl),complex)
 for el,x,occ,u,U,R in ATOMS:
  a,b=map(np.asarray,st.COEFF[el]);fe=np.exp(-s2[:,None]*b)@a
  if U is not None:
   k=(hkl@R)*np.linalg.norm(g.B,axis=0);d=np.einsum('ni,ij,nj->n',k,U,k)
  else:d=gl**2*u
  F+=occ*fe*np.exp(-2*np.pi**2*d+2j*np.pi*(hkl@x))
 return F
def lattice(maxg):
 lim=np.ceil(maxg*np.linalg.norm(np.linalg.inv(g.B),axis=1)).astype(int)
 H=np.stack(np.meshgrid(*[np.arange(-k,k+1) for k in lim],indexing='ij'),axis=-1).reshape(-1,3)
 return H[np.linalg.norm(H@g.B.T,axis=1)<=maxg+1e-10],lim
# Precompute signed complex structure factors; centrosymmetric CIF => real coefficients.
pool,LIM=lattice(1.65);FH,FLIM=lattice(3.30)
FG=np.zeros(tuple(2*FLIM+1),np.float64)
def precompute():
 F=complex_F(FH);assert np.max(abs(F.imag))<1e-8
 assert np.allclose(abs(F[:100])**2,st.factors(FH[:100],g.B,ATOMS),atol=1e-8)
 FG[tuple((FH+FLIM).T)]=F.real
 return {'max_imag':float(max(abs(F.imag))),'grid_reflections':len(FH),'cell_volume_A3':CELL,'lambda_A':LAM,'gamma':GAMMA}
def beamset(hkl,R,cap):
 # Explicit direct beam and observed beams; possible other reciprocal lattice beams
 # chosen by estimated closest approach to Bragg over the widest tested cone.
 xyz=pool@g.B.T@R.T;rad=np.linalg.norm(xyz[:,:2],axis=1);z=xyz[:,2];norm=np.linalg.norm(xyz,axis=1)
 s0=z*np.cos(np.deg2rad(1.2))+.5*LAM*norm**2
 proximity=np.maximum(abs(s0)-rad*np.sin(np.deg2rad(1.2)),0)
 # Same policy for both branch hypotheses. Keep far-off measured reflections anyway.
 order=np.argsort(proximity+.003*norm**2,kind='stable')
 first=[(0,0,0)]+[tuple(x) for x in hkl];seen=set(first);assert len(seen)==len(first)
 for j in order:
  k=tuple(pool[j])
  if k in seen:continue
  if proximity[j]>.035:continue
  first.append(k);seen.add(k)
  if len(first)>=cap:break
 H=np.array(first);assert len(H)<=cap
 return H
def matrix(H,R):
 xyz=H@g.B.T@R.T;delta=H[:,None,:]-H[None,:,:]
 assert np.all(abs(delta)<=FLIM)
 F=FG[tuple((delta+FLIM).transpose(2,0,1))]
 # F is centrosymmetric and real. Paraxial coupling = gamma*lambda*F/volume in rad/A.
 # Remove mean potential diagonal, common phase only.
 coupling=GAMMA*LAM/CELL*F;np.fill_diagonal(coupling,0)
 assert np.allclose(coupling,coupling.T,atol=1e-12)
 return xyz,coupling
def ped(xyz,coupling,angle,nphi,thick=THICK):
 n=len(xyz);out=np.zeros((len(thick),n));max_loss=0.;g2=(xyz**2).sum(axis=1)
 th=np.deg2rad(angle)
 for ph in np.arange(nphi)*2*np.pi/nphi:
  k=np.array([np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)])
  S=-(xyz@k+.5*LAM*g2)
  H=coupling.copy();H[np.diag_indices(n)]=2*np.pi*S
  w,v=eigh(H,check_finite=False,driver='evd')
  # t in nm, convert to A. Initial state is direct beam (index 0).
  wave=v@(v[0,:,None]*np.exp(1j*w[:,None]*thick[None,:]*10))
  I=abs(wave.T)**2
  max_loss=max(max_loss,float(np.max(abs(I.sum(axis=1)-1))))
  out+=I/nphi
 assert max_loss<1e-8,max_loss
 return out,max_loss
def tests():
 # Exact symmetric two-beam case: sin^2(c*t); no potential -> no scattering.
 cc=.004;xy=np.zeros((2,3));th=np.array([1.,10.,40.]);I,err=ped(xy,np.array([[0.,cc],[cc,0.]]),0,1,th)
 assert np.allclose(I[:,1],np.sin(cc*th*10)**2,atol=1e-12)
 Q,_=ped(xy,np.zeros((2,2)),1,8,th);assert np.allclose(Q[:,0],1)
 return {'two_beam_max_abs_error':float(max(abs(I[:,1]-np.sin(cc*th*10)**2))),'flux_max_abs_error':err}
# predeclared grid: coarse and refined at measured angle, stress at ±0.2 degrees;
# same nominal thickness grid and geometry for both branches.
MODES=[('coarse_1deg',96,24,1.),('refined_1deg',160,48,1.),('low_angle',160,36,.8),('high_angle',160,36,1.2)]
D=pd.read_csv('batch23/structure_observations.csv')
FR=pd.read_csv('batch23/frame_results.csv');VR=pd.read_csv('batch23/heldout_intensity_check.csv')
screen=VR[VR.hybrid_stable95.isin(['A','B'])&VR.hybrid_stable95.eq(VR.all_train_test_same)].merge(FR[['frame','prior_candidate']],on='frame')
def solve(i):
 d=D[D.frame==i];r=g.profiles[i];hkl=d[['h','k','l']].to_numpy(int);hB=hkl@g.T.T;n=len(hkl)
 y=g.correction(r,r['q'],g.calm[g.fold.get(i,i%5)]);fit=g.pair(r,y,robust=True,double=True)
 arr=np.empty((len(MODES),2,len(THICK),n));counts={};loss=0
 for b,hh in enumerate([hkl,hB]):
  R=fit[b][0]
  assert np.linalg.det(R)>.999
  for mi,(name,cap,nphi,angle) in enumerate(MODES):
   H=beamset(hh,R,cap);xyz,C=matrix(H,R);p,err=ped(xyz,C,angle,nphi);loss=max(loss,err)
   arr[mi,b]=p[:,1:n+1];counts[name+'_'+str(b)]=len(H)
 return dict(frame=i,h=hkl,intensity=d.intensity_counts.to_numpy(),pred=arr,counts=counts,flux_error=loss)
def run():
 t=time.time();pre=precompute();unit=tests();print('tests',pre,unit,flush=True)
 # Linux process fork retains read-only structure factors and geometry
 selected=list(screen.frame.astype(int));results=[]
 with ProcessPoolExecutor(max_workers=6,initializer=precompute if os.name=='nt' else None) as ex:
  fut={ex.submit(solve,i):i for i in selected}
  for task in as_completed(fut):
   r=task.result();results.append(r)
   if len(results)%6==0 or len(results)==len(selected):print('simulated',len(results),'/',len(selected),'elapsed',round(time.time()-t,1),flush=True)
   np.savez_compressed(O/f"pattern_{r['frame']}.npz",h=r['h'],intensity=r['intensity'],pred=r['pred'],counts=json.dumps(r['counts']),flux=r['flux_error'])
 (O/'simulation_metadata.json').write_text(json.dumps(dict(modes=MODES,thickness_nm=THICK.tolist(),assumed_voltage_V=VOLT,tests=unit,structure_tests=pre,elapsed_s=time.time()-t,max_flux_error=max(r['flux_error'] for r in results),patterns=selected),indent=2))
if __name__=='__main__':run()
