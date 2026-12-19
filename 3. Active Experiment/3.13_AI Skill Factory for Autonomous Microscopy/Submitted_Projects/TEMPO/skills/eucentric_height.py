"""Tilt-parallax height correction for the calibrated TEM simulator."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.fft import fft2, ifft2, fftshift
from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType

SKILL=dict(name='eucentric_height',task='eucentric_height',description='Measure parallax using registered tilt pairs',instrument='TEM',parameters={})
# Apparent image motion for a positive correction, in (row, column).
AXIS = np.array([-np.cos(np.deg2rad(83.77)), np.sin(np.deg2rad(83.77))])

def align(a,b):
    if a.shape != b.shape or a.ndim != 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Invalid camera data')
    if np.array_equal(a,b) or min(a.std(),b.std()) <= 0:
        raise ValueError('Blank or duplicate images')
    window=np.outer(np.hanning(len(a)),np.hanning(a.shape[1])).astype('f')
    def transform(im):
        x=gaussian_filter(im.astype('f'),1.5)
        return fft2((x-gaussian_filter(x,4))*window)
    cross=transform(b)*transform(a).conj()
    cross/=np.maximum(abs(cross),abs(cross).max()*1e-4+1e-20)
    corr=fftshift(ifft2(cross).real)
    index=np.unravel_index(corr.argmax(),corr.shape)
    peak=float(corr[index])
    shift=np.array(index,dtype=float)-np.array(corr.shape)//2
    for axis in range(2):
        i=list(index)
        i[axis]-=1
        left=float(corr[tuple(i)])
        i[axis]=(i[axis]+2)%corr.shape[axis]
        right=float(corr[tuple(i)])
        shift[axis]+=0.5*(right-left)/max(2*peak-left-right,1e-20)
    y,x=index
    corr[max(0,y-6):y+7,max(0,x-6):x+7]=0
    q=(peak-float(corr.mean()))/max(float(corr.std()),1e-20)
    ratio=peak/max(float(corr.max()),1e-20)
    return shift,peak,q,ratio

def infer(shift,span,px,q,ratio):
    if not np.isfinite([*shift,span,px,q,ratio]).all() or not .001<span<.08 or not 0<px<100:
        return None,'invalid geometry'
    if q<12 or ratio<1.35:
        return None,'ambiguous peak'
    along=float(shift@AXIS)
    across=abs(shift[0]*AXIS[1]-shift[1]*AXIS[0])
    if across>1.2+.035*abs(along) or max(abs(shift))>420:
        return None,'off-axis displacement'
    dz=along*px/span
    # Heuristic pixel localization allowance and relative scale uncertainty.
    uncertainty=(.18+3/q)*px/span+.002*abs(dz)
    if abs(dz)>115000 or uncertainty>460:
        return None,'correction or uncertainty limit'
    return (dz,uncertainty),None

def run(m,**params):
    stage=m.specimen.stage
    mag=m.optics.magnification
    focus=m.optics.focusing.tem
    p=stage.position
    old,brightness,df=mag.value,m.optics.intensity,focus.defocus
    history=[]
    def pair(t,defocus):
        focus.defocus=defocus
        images=[]; angles=[]
        for a in (-t,t):
            stage.absolute_move(StagePosition(a=float(a)))
            angles.append(stage.position.a)
            im=m.acquisition.acquire_camera_image(CameraType.BM_CETA,1024,1.)
            images.append(im.data)
        px=im.metadata.binary_result.pixel_size.x*1e9
        span=np.sin(angles[1])-np.sin(angles[0])
        shift,peak,q,ratio=align(*images)
        est,why=infer(shift,span,px,q,ratio)
        history.append(dict(request_rad=[-t,t],actual_rad=angles,span_rad=angles[1]-angles[0],
            sine_span=span,px_nm=px,shape=list(images[0].shape),defocus_m=defocus,
            std=[float(x.std()) for x in images],peak=peak,confidence=q,peak_ratio=ratio,
            shift_rc=shift.tolist(),rejection=why,estimate_nm=None if est is None else est[0],
            uncertainty_nm=None if est is None else est[1]))
        return est
    travel=0.
    try:
        mag.value=min(mag.available_values,key=lambda a:abs(a.nominal-20000))
        m.optics.intensity=.63
        options=[(.004,0.),(.006,-8e-6),(.005,8e-6)]
        for t,setting in options:
            obs=pair(t,setting)
            if obs is not None:break
        else:raise ValueError('No reliable parallax after bounded retries')
        dz,unc=obs
        for step in range(2):
            if abs(dz)+unc<300:break
            if abs(dz)<=unc and abs(dz)+unc>=450:
                raise ValueError('Indeterminate correction direction')
            travel+=abs(dz)
            if not np.isfinite(travel) or travel>115000:raise ValueError('Excessive correction')
            history[-1]['command_nm']=dz
            stage.absolute_move(StagePosition(z=float(stage.position.z+dz*1e-9)))
            # Keep the one-pair path only if a 2% pitch error fits inside the reserve.
            if step or (unc+.02*abs(dz)<450 and abs(dz)>1400):break
            fine=pair(.018,-8e-6)
            if fine is None:raise ValueError('Unverified correction')
            dz,unc=fine
            if abs(dz)>900+.03*travel:raise ValueError('Inconsistent refinement')
        return dict(z_m=stage.position.z)
    except BaseException:
        if travel:stage.absolute_move(StagePosition(z=p.z))
        raise
    finally:
        try:stage.absolute_move(StagePosition(a=p.a))
        finally:
            mag.value=old
            m.optics.intensity=brightness
            focus.defocus=df
