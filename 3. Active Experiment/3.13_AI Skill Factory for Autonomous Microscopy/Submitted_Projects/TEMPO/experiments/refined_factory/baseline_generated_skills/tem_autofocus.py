import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType as C
SKILL = dict(task="tem_autofocus")

def run(m):
    f = m.optics.focusing.tem
    m.optics.intensity = .50
    initial = center = f.defocus
    try:
        for step, radius in [(1000, 3), (300, 2), (80, 2)]:
            values = []
            zs = center + np.arange(-radius, radius+1)*step*1e-9
            for z in zs:
                f.defocus = float(z)
                a = m.acquisition.acquire_camera_image(C.BM_CETA,512,.2).data[64:-64,64:-64]
                values.append(a.std()/a.mean() if a.std() and a.mean() else np.inf)
            if not np.isfinite(min(values)):
                raise ValueError("no focus texture")
            i=int(np.argmin(values))
            center=float(zs[i])
            if step==80 and 0<i<len(zs)-1:
                l,c,r=values[i-1:i+2]
                curvature=l+r-2*c
                if np.isfinite(curvature) and curvature>0:
                    center+=float(.5*step*1e-9*(l-r)/curvature)
        f.defocus = center
        return dict(defocus_m=center)
    except Exception:
        f.defocus = initial
        raise
