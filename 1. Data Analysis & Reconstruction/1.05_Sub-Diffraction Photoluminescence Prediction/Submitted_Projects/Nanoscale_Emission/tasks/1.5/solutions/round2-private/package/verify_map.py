"""Rebuild Gaussian integration matrices and bilinear sampling with NumPy alone."""
import numpy as np
from pathlib import Path
def operator(n,coord):
    grid=np.arange(-8,9)
    kernel=np.exp(-grid**2/8.)
    kernel/=kernel.sum()
    ix=np.arange(n)[:,None]+grid
    reflect=np.where(ix<0,-ix-1,np.where(ix>=n,2*n-1-ix,ix))
    g=np.sum(np.eye(n)[reflect]*kernel[None,:,None],axis=1)
    c=np.clip(coord,0,n-1)
    i=c.astype(int)
    return g[i]+(c-i)[:,None]*(g[np.minimum(i+1,n-1)]-g[i])
def verify(path):
    with np.load(path) as a:
        x,z=a['fine'],a['alternative_fine']
        dy,dx=a['shift_yx']
        v=operator(64,(np.arange(22)+.5)*64/22-.5+dy)
        u=operator(128,(np.arange(40)+.5)*128/40-.5+dx)
        gap=float(np.sqrt(np.mean((x-z)**2)))
        diff=float(np.max(abs(v@(x-z)@u.T)))
        err=float(np.max(abs(v@x@u.T-a['projection'])))
        minimum=float(min(x.min(),z.min()))
        assert gap>=20 and max(diff,err)<1e-7 and minimum>0
        assert np.isfinite(a['fine_deletion_sd']).all() and (a['fine_deletion_sd']>=0).all()
        w=float(sorted(a['calibration_abs'])[792])
        np.testing.assert_allclose((a['upper90']-a['lower90'])/2,w)
        return dict(rms_gap=gap,max_optical_gap=diff,max_forward_error=err,minimum=minimum,halfwidth=w,shift=[int(dy),int(dx)],clamped=int((~a['inside']).sum()))
if __name__=='__main__':print(verify(Path.cwd()/'map.npz'))
