"""Simulator skill. The generated numerical planner only receives offset and contrast lists."""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType as C
SKILL = dict(name="tem_autofocus",task="tem_autofocus",instrument="TEM",description="History-based contrast search",parameters={})

# __KERNEL__

def run(m, **params):
    f=m.optics.focusing.tem
    initial,brightness=f.defocus,m.optics.intensity
    xs,ys=[],[]
    try:
        m.optics.intensity=.50
        for _ in range(18):
            offset,done=choose(xs[:],ys[:])
            if type(offset) not in (int,float) or not -3800<=offset<=3800 or type(done)!=bool:
                raise ValueError('Invalid planner output')
            if done:
                if len(xs)<3: raise ValueError('Insufficient measurements')
                f.defocus=float(initial+offset*1e-9)
                return dict(defocus_m=f.defocus,frames=len(xs))
            if len(xs)>=17 or any(abs(offset-x)<.01 for x in xs):
                raise ValueError('Duplicate or excess measurement')
            f.defocus=float(initial+offset*1e-9)
            a=m.acquisition.acquire_camera_image(C.BM_CETA,512,.2).data[64:-64,64:-64]
            if not np.isfinite(a).all() or a.mean()<=0 or a.std()<=0:
                raise ValueError('Invalid contrast')
            xs.append(float(offset))
            ys.append(float(a.std()/a.mean()))
    except Exception:
        f.defocus=initial
        raise
    finally:
        m.optics.intensity=brightness
