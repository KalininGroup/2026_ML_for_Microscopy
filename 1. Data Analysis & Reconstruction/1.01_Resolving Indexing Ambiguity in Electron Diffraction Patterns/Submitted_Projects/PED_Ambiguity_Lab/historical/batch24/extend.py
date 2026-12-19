"""Additional basis/angular resolution and incident-center tilt stress."""
from pathlib import Path
import json,time,os
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation
import dynamical as d
O=d.O
MOD=[('expanded_1deg',256,96,1.,0.,0.),('dense_1deg',320,144,1.,0.,0.),('tilt_x_plus',256,72,1.,.15,0.),('tilt_x_minus',256,72,1.,-.15,0.),('tilt_y_plus',256,72,1.,0.,.15),('tilt_y_minus',256,72,1.,0.,-.15)]
def ped(xyz,coupling,angle,nphi,tx,ty):
 th=np.deg2rad(angle);rot=Rotation.from_rotvec(np.deg2rad([tx,ty,0])).as_matrix()
 g2=(xyz**2).sum(axis=1);n=len(xyz);out=np.zeros((len(d.THICK),n));loss=0.
 for ph in np.arange(nphi)*2*np.pi/nphi:
  k=rot@np.array([np.sin(th)*np.cos(ph),np.sin(th)*np.sin(ph),np.cos(th)])
  S=-(xyz@k+.5*d.LAM*g2)
  H=coupling.copy();H[np.diag_indices(n)]=2*np.pi*S
  w,v=eigh(H,check_finite=False,driver='evd');wave=v@(v[0,:,None]*np.exp(1j*w[:,None]*d.THICK[None,:]*10))
  I=abs(wave.T)**2;loss=max(loss,float(np.max(abs(I.sum(axis=1)-1))));out+=I/nphi
 assert loss<1e-8
 return out,loss
def calc(i):
 z=np.load(O/f'pattern_{i}.npz');prior=z['pred'][:4];h=z['h'];hB=h@d.g.T.T;n=len(h);I=z['intensity'];counts=json.loads(str(z['counts']));oldflux=float(z['flux'])
 r=d.g.profiles[i];y=d.g.correction(r,r['q'],d.g.calm[d.g.fold.get(i,i%5)]);fit=d.g.pair(r,y,robust=True,double=True)
 P=np.empty((len(MOD),2,len(d.THICK),n));loss=oldflux
 for b,hh in enumerate([h,hB]):
  R=fit[b][0];cache={}
  for mi,(name,cap,nphi,angle,tx,ty) in enumerate(MOD):
   if cap not in cache:
    H=d.beamset(hh,R,cap);xyz,C=d.matrix(H,R);cache[cap]=(H,xyz,C)
   H,xyz,C=cache[cap];p,err=ped(xyz,C,angle,nphi,tx,ty);loss=max(loss,err)
   P[mi,b]=p[:,1:n+1];counts[name+'_'+str(b)]=len(H)
 np.savez_compressed(O/f'pattern_{i}.npz',h=h,intensity=I,pred=np.concatenate([prior,P]),counts=json.dumps(counts),flux=loss)
 return i,loss
def main():
 t=time.time();d.precompute();meta=json.loads((O/'simulation_metadata.json').read_text());selected=meta['patterns'];res=[]
 with ProcessPoolExecutor(max_workers=6,initializer=d.precompute if os.name=='nt' else None) as ex:
  fut={ex.submit(calc,i):i for i in selected}
  for a in as_completed(fut):
   i,loss=a.result();res.append(loss)
   if len(res)%6==0 or len(res)==len(selected):print('extended',len(res),'/',len(selected),'elapsed',round(time.time()-t,1),flush=True)
 meta.update(modes=meta['modes'][:4]+[list(x) for x in MOD],extension_elapsed_s=time.time()-t,max_flux_error=max(res),tilt_note='Precession cone center shifted ±0.15 degrees about lab x/y; sensitivity, not measured uncertainty.')
 (O/'simulation_metadata.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
