"""Generate labeled synthetic TIFF and ZIP input, not experimental aspirin."""
from pathlib import Path
import sys,zipfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from pedambiguity.crystal import Crystal
from scipy.spatial.transform import Rotation
p=Path(__file__).resolve().parent
cr=Crystal(p/"demo.cif");rng=np.random.default_rng(8);center=(96.35,95.68);cal=.006
h=np.array([(a,b,0) for a in range(-4,5) for b in range(-3,4) if (a,b)!=(0,0)])
rot=Rotation.from_euler("z",17,degrees=True).as_matrix();q=h@cr.B.T@rot.T/cal
x,y=np.meshgrid(np.arange(192),np.arange(192));F=abs(cr.F(h))**2
for i in range(2):
    im=np.full(x.shape,12.);im+=800*np.exp(-((x-center[0])**2+(y-center[1])**2)/(2*1.4**2))
    for (dx,dy,_),v in zip(q,F):
        X=center[0]+dx;Y=center[1]-dy
        if 7<X<185 and 7<Y<185:
            im+=(55+min(v*5,480))*np.exp(-((x-X)**2+(y-Y)**2)/(2*1.2**2))
    im=rng.poisson(im).astype(np.uint16)
    Image.fromarray(im).save(p/f"demo_{i+1}.tiff")
with zipfile.ZipFile(p/"demo_tiffs.zip","w",zipfile.ZIP_DEFLATED) as z:
    for i in range(2):z.write(p/f"demo_{i+1}.tiff",f"demo_{i+1}.tiff")
print("Generated two synthetic frames. Calibration .006 A^-1/px; 200 kV; 1 degree; center 96.35,95.68.")
