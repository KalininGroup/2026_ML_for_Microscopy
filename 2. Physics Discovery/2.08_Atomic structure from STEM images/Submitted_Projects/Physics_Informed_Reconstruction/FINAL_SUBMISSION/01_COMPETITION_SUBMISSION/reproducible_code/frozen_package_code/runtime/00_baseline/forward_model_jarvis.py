"""Run public STEMConv and original replication routines with local array adapters."""
import numpy as np
from source.jarvis_core import STEMConv,Atoms
from forward_model_independent import rotation
def render_A(obj,scale=.05,angle=0,mirror=False,offset=(0,0),sigma=.5,p=1.7,ratio=.5,lor=.5,eps=.6,N=256,details=False):
 L=np.array(obj['L'])@np.diag([1,-1 if mirror else 1,1])
 atoms=Atoms(L,obj['Z'],obj['xyz'])
 # Centering the supercell instead of the motif contributes a half-period for even repeat counts.
 reps=3*(np.floor_divide((N-1)*scale,np.linalg.norm(L,axis=1)[:2])+1)
 delta=(np.asarray(offset)+(reps-1)*.5+.5)%1-.5
 shift=delta@L[:2,:2]@rotation(angle,False)
 simulator=STEMConv(output_size=[N,N],power_factor=p,gaussian_width=sigma,lorentzian_width=lor,intensity_ratio=ratio,nbins=100)
 result=simulator.simulate_surface(atoms,px_scale=scale,rot=angle,shift=shift,eps=eps)
 return result if details else result[0]
