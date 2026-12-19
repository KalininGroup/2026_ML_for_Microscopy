import numpy as np
from autoscript_tem_microscope_client.structures import RunApertureCenteringSettings,RunBeamCenteringSettings,Point
from autoscript_tem_microscope_client.enumerations import CameraType
from math import sqrt

def choose(xs, ys):
    sx = sorted(xs)
    sy = sorted(ys)
    nx = len(sx)
    ny = len(sy)
    if nx % 2 == 1:
        mx = sx[nx // 2]
    else:
        mx = (sx[nx // 2 - 1] + sx[nx // 2]) / 2
    if ny % 2 == 1:
        my = sy[ny // 2]
    else:
        my = (sy[ny // 2 - 1] + sy[ny // 2]) / 2
    cx = (1600 - mx) / 348
    cy = (-1200 - my) / -348
    if cx > 9:
        cx = 9
    if cx < -9:
        cx = -9
    if cy > 9:
        cy = 9
    if cy < -9:
        cy = -9
    return (cx, cy)

SKILL=dict(name='center_c2_aperture',task='center_c2_aperture',instrument='TEM',description='Calibrate aperture response around crossover and cancel excess beam walk',parameters={})
def run(m,**params):
    ap=m.optics.aperture_mechanisms.C2
    screen=m.detectors.screen
    old=m.optics.intensity
    mag=m.optics.magnification
    start=mag.value
    initial=ap.position
    inserted=screen.position=='Inserted'
    try:
        m.auto_functions.run_aperture_centering(RunApertureCenteringSettings('C2',1e-9,[],16,True,False,False))
        # Recentre the beam independently before estimating its motion.
        m.auto_functions.run_beam_centering(RunBeamCenteringSettings(maximum_iterations=12,maximum_allowed_distance=1e-9,beam_diameter_change_allowed=True))
        screen.insert()
        mag.value=min(mag.available_values,key=lambda v:abs(v.nominal-10000))
        def centroid(i):
            m.optics.intensity=float(i-.004)
            m.optics.intensity=float(i)
            im=m.acquisition.acquire_camera_image(CameraType.FLUCAM,512,.35)
            a=im.data.astype(float)
            w=a>np.percentile(a,99.95)*.48
            if w.mean()<.004 or w.mean()>.50: return None
            coords=np.argwhere(w)-255.5
            if np.percentile(np.linalg.norm(coords,axis=1),99.9)>253: return None
            return coords.mean(axis=0)[::-1]*im.metadata.binary_result.pixel_size.x*1e9
        def measure(x):
            ap.position=Point(x=float(x[0]),y=float(x[1]))
            samples=[]
            for i in np.arange(.434,.526,.010):
                c=centroid(i)
                if c is not None: samples.append((i,c))
            slopes=[(b-a)/(j-i) for i,a in samples for j,b in samples if j-i>.016]
            if not slopes: raise ValueError('Too few complete beam discs')
            return np.asarray(choose(*np.asarray(slopes).T.tolist()),dtype=float)
        x=np.array([ap.position.x,ap.position.y])
        for _ in range(3):
            try:
                y=measure(x)
            except ValueError:
                # Recover a clipped footprint with a wider field after recentering.
                mag.value=start
                m.auto_functions.run_aperture_centering(RunApertureCenteringSettings('C2',1e-9,[],16,True,False,False))
                screen.insert()
                mag.value=min(mag.available_values,key=lambda v:abs(v.nominal-8000))
                x=np.array([ap.position.x,ap.position.y])
                y=measure(x)
            if y.shape!=(2,) or not np.isfinite(y).all(): raise ValueError('Invalid correction')
            step=np.clip(y,-9.,9.)*1e-6
            x+=step
            ap.position=Point(x=float(x[0]),y=float(x[1]))
            if np.linalg.norm(step)<1.1e-7: break
        return dict(position=x.tolist())
    except Exception:
        ap.position=initial
        raise
    finally:
        mag.value=start
        m.optics.intensity=old
        if not inserted: screen.retract()
