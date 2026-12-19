"""Measure intensity-dependent beam walk using complete discs."""
import numpy as np
from autoscript_tem_microscope_client.structures import RunApertureCenteringSettings,RunBeamCenteringSettings,Point
from autoscript_tem_microscope_client.enumerations import CameraType
SKILL=dict(name='center_c2_aperture',task='center_c2_aperture',instrument='TEM',description='Centre the C2 aperture on the intensity-walk null (beam stationary through crossover)',parameters={})
MODE='median'
# Intensity-walk target (nm per unit intensity, image frame). With the beam on the C2 lens axis a centred C2
# aperture leaves the beam stationary when the intensity changes (null walk), the standard condenser-aperture criterion.
WALK_TARGET_NM=np.array([0.,0.])

def disc(a,px):
    if not np.isfinite(a).all() or not np.isfinite(px) or px<=0:raise ValueError('Invalid beam data')
    base,high=np.percentile(a,[10,99.95])
    if high<=base:return None
    w=a>base+.48*(high-base)
    if w.mean()<.004 or w.mean()>.50:return None
    coords=np.argwhere(w)-(np.array(a.shape)-1)/2
    if np.percentile(np.linalg.norm(coords,axis=1),99.9)>253:return None
    return coords.mean(axis=0)[::-1]*px

def slope(samples):
    if len(samples)<4 or np.ptp([s[0] for s in samples])<.05:raise ValueError('Too few complete beam discs')
    slopes=np.array([(b-a)/(j-i) for i,a in samples for j,b in samples if j-i>.016])
    beta=np.median(slopes,axis=0)
    if MODE=='irls':
        t=np.array([v[0] for v in samples])
        y=np.array([v[1] for v in samples])
        X=np.column_stack([np.ones(len(t)),t-t.mean()])
        fit=np.array([np.median(y-X[:,1,None]*beta,axis=0),beta])
        for _ in range(3):
            err=np.linalg.norm(y-X@fit,axis=1)
            w=np.sqrt(np.minimum(1.,1.5*max(.05,np.median(err))/np.maximum(err,1.e-8)))[:,None]
            fit=np.linalg.lstsq(X*w,y*w,rcond=None)[0]
        beta=fit[1]
    if not np.isfinite(beta).all():raise ValueError('Invalid slope')
    return beta

def run(m,**params):
    ap=m.optics.aperture_mechanisms.C2
    screen=m.detectors.screen
    mag=m.optics.magnification
    old,start,initial=m.optics.intensity,mag.value,ap.position
    beam=m.optics.deflectors.beam_shift
    inserted=screen.position=='Inserted'
    history=[]
    try:
        def center():
            m.auto_functions.run_aperture_centering(RunApertureCenteringSettings('C2',1e-9,[],16,True,False,False))
        center()
        m.auto_functions.run_beam_centering(RunBeamCenteringSettings(maximum_iterations=12,maximum_allowed_distance=1e-9,beam_diameter_change_allowed=True))
        screen.insert()
        mag.value=min(mag.available_values,key=lambda v:abs(v.nominal-10000))
        def centroid(i):
            m.optics.intensity=float(i-.004)
            m.optics.intensity=float(i)
            im=m.acquisition.acquire_camera_image(CameraType.FLUCAM,512,.35)
            return disc(im.data,im.metadata.binary_result.pixel_size.x*1e9)
        def measure(x):
            ap.position=Point(x=float(x[0]),y=float(x[1]))
            samples=[]
            for i in [.434,.454,.474,.484,.504,.524]:
                c=centroid(i)
                if c is not None:samples.append((i,c))
            beta=slope(samples)
            return (WALK_TARGET_NM-beta)/[348.,-348.]
        x=np.array([ap.position.x,ap.position.y])
        origin=x.copy()
        recovered=False
        for _ in range(3):
            try:y=measure(x)
            except ValueError:
                if recovered:raise
                recovered=True
                mag.value=start
                center()
                screen.insert()
                mag.value=min(mag.available_values,key=lambda v:abs(v.nominal-8000))
                x=np.array([ap.position.x,ap.position.y])
                y=measure(x)
            if not np.isfinite(y).all() or max(abs(y))>9:raise ValueError('Excessive aperture step')
            history.append(y.tolist())
            x+=y*1e-6
            if max(abs(x-origin))>10e-6:raise ValueError('Excessive aperture travel')
            ap.position=Point(x=float(x[0]),y=float(x[1]))
            if np.linalg.norm(y)<.11:return dict(position=x.tolist())
        raise ValueError('Aperture did not converge')
    except BaseException:
        ap.position=initial
        m.optics.deflectors.beam_shift=beam
        raise
    finally:
        mag.value=start
        m.optics.intensity=old
        if inserted:screen.insert()
        else:screen.retract()
