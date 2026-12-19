"""One-period HAADF multislice response. abTEM array axis 0 is scan x."""
from pathlib import Path
import numpy as np,os,sys,json,time,hashlib
import abtem,ase
from ase import Atoms
wd=Path(__file__).resolve().parent
out=Path(os.environ['STEM_SIM'])
def cell(d,axis,whole):
 a=3.905
 frac=np.array([[0,0,.25],[.5,.5,.75],[.5,.5,.25],[0,.5,.75],[.5,0,.75]])
 frac[1,axis]+=d/(100*a)
 if whole:frac[2,axis]+=d/(100*a)
 return Atoms('SrTiO3',scaled_positions=frac,cell=[a,a,a],pbc=True).repeat((3,3,8))
def render(d,axis,whole,tilt,astig):
 a=3.905
 pot=abtem.Potential(cell(d,axis,whole),gpts=192,slice_thickness=a/2,projection='finite',parametrization='lobato',device='cpu')
 beam=abtem.Probe(energy=200e3,semiangle_cutoff=22,tilt=(tilt,0.),C12=astig,phi12=0.,device='cpu')
 beam.grid.match(pot)
 scan=abtem.GridScan(start=(a,a),end=(2*a,2*a),gpts=(32,32),endpoint=False)
 det=abtem.AnnularDetector(inner=60,outer=110)
 meas=beam.scan(potential=pot,scan=scan,detectors=det,max_batch=32,lazy=False)
 im=np.asarray(meas.array,dtype=float).squeeze().T
 assert im.shape==(32,32) and np.isfinite(im).all() and im.max()>im.min()>=0
 return im
def main():
 assert (wd/'protocol.lock.json').exists()
 out.mkdir(parents=True,exist_ok=True)
 print(abtem.__version__,ase.__version__,flush=True)
 cfg=[]
 for whole in (0,1):
  for tilt,astig in ([(0,0),(-6,0),(6,0),(0,30)] if not whole else [(0,0)]):
   for axis in (0,1):
    for d in [0,-5,5,-10,10,-20,20]:
     if d==0 and (axis or whole):continue
     cfg.append((d,axis,whole,tilt,astig))
 for j,t in enumerate(cfg):
  dest=out/('scene%03d.npz'%j)
  if dest.exists():
   with np.load(dest)as saved:assert tuple(saved['settings'])==t
   continue
  tic=time.monotonic()
  im=render(*t)
  with dest.with_suffix('.part').open('wb')as f:np.savez(f,image=im,settings=np.array(t))
  dest.with_suffix('.part').replace(dest)
  print(j+1,len(cfg),t,round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':main()
