"""Forward-image check: render a candidate crystal with the organizers' exact STEM simulator (JARVIS STEMConv,
via repo render_A) and measure how well it reproduces the input image.

Comparison is done in the folded tile (all copies of the unit cell averaged, imaging.Cell), which removes noise and
makes the unknown global translation a periodic shift found exactly by FFT cross-correlation. Gain and background are
fitted by least squares because images are 0-255 rescaled. Heights do not affect the image (projection along z).
Lower `nrmse` = better match."""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.fft import fft2,ifft2
BASE=Path('/home/chenchuhuihu/hackthon/repo/runtime/00_baseline')
if str(BASE) not in sys.path:sys.path.insert(0,str(BASE))
from forward_model_jarvis import render_A
from imaging import Cell
from pymatgen.core import Element
ZN={}
def z_of(e):
 if e not in ZN:ZN[e]=Element(e).Z
 return ZN[e]
def render(L2,c,frac,elements,blur=1.0):
 """L2: 2x2 in-plane basis in image (row,col) Angstrom; frac: Nx3 fractional; returns 256x256 float image."""
 L3=np.zeros((3,3));L3[:2,:2]=L2;L3[2,2]=c
 im=render_A(dict(L=L3.tolist(),Z=[z_of(e) for e in elements],xyz=np.asarray(frac,float).tolist()))
 return gaussian_filter(im,blur) if blur else im
def match(im,L2,sim,cell=None):
 """Compare real image and simulated image in the folded tile of lattice L2. Returns dict(nrmse, pearson)."""
 cell=cell or Cell(np.asarray(im,float),np.asarray(L2,float))
 a=cell.y;b=cell.fold(np.asarray(sim,float))
 A=a-a.mean();B=b-b.mean()
 cc=ifft2(fft2(A)*np.conj(fft2(B))).real;s=np.unravel_index(cc.argmax(),cc.shape)
 b=np.roll(B,s,axis=(0,1))
 g=max(0.,(A*b).sum()/max((b*b).sum(),1e-12));r=A-g*b
 return dict(nrmse=float(np.sqrt((r*r).mean())/max(A.std(),1e-9)),pearson=float((A*b).sum()/np.sqrt((A*A).sum()*(b*b).sum()+1e-12)),shift=[int(s[0]),int(s[1])])
