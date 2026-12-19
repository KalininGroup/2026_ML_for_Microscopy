"""Local TEM twin candidate algorithms. All measurements use client images."""
import numpy as np
from scipy.ndimage import gaussian_filter

def register(a,b,phase=True):
    def transform(x):
        x=x.astype(float)
        w=np.hanning(x.shape[0])[:,None]*np.hanning(x.shape[1])
        return np.fft.fft2((x-gaussian_filter(x,4))*w)
    cross=transform(b)*transform(a).conj()
    if phase:
        cross/=np.maximum(abs(cross),abs(cross).max()*1e-4+1e-20)
    r=np.fft.fftshift(np.fft.ifft2(cross).real)
    peak=np.unravel_index(r.argmax(),r.shape)
    shift=np.array(peak,dtype=float)-np.array(r.shape)//2
    for axis in range(2):
        l,h=[np.roll(r,i,axis)[peak] for i in (1,-1)]
        shift[axis]+=0.5*(h-l)/max(2*r[peak]-l-h,1e-20)
    return shift,float((r.max()-r.mean())/(r.std()+1e-20))

from autoscript_tem_microscope_client.structures import StagePosition
from autoscript_tem_microscope_client.enumerations import CameraType
from math import sqrt

# __KERNEL__

SKILL=dict(name='eucentric_height',task='eucentric_height',description='Measure parallax using registered tilt pairs',instrument='TEM',parameters={})
def run(m,**params):
    stage=m.specimen.stage
    mag=m.optics.magnification
    old,initial,angle=mag.value,m.optics.intensity,stage.position.a
    try:
        mag.value=min(mag.available_values,key=lambda a:abs(a.nominal-20000))
        m.optics.intensity=.63
        m.optics.focusing.tem.defocus=0.
        corrected=False
        for t in [.004,.018,.035]:
            images=[]; angles=[]
            for a in [-t,t]:
                stage.absolute_move(StagePosition(a=a))
                angles.append(stage.position.a)
                im=m.acquisition.acquire_camera_image(CameraType.BM_CETA,1024,1.)
                images.append(gaussian_filter(im.data.astype(float),1.5))
            shift,q=register(*images)
            span=np.sin(angles[1])-np.sin(angles[0])
            correction=choose([*shift.tolist(),q],[float(span),im.metadata.binary_result.pixel_size.x*1e9])
            if not np.isfinite(correction) or abs(correction)>115000:
                # Once corrected, keep the last reliable estimate if the finer tilt loses contrast.
                if corrected: return dict(z_m=stage.position.z,refinement='low confidence')
                raise ValueError('No reliable initial parallax')
            dz=correction*1e-9
            if abs(dz)<.23e-6: break
            if abs(dz)>115e-6: raise ValueError('Excessive correction')
            stage.absolute_move(StagePosition(z=float(stage.position.z+dz)))
            corrected=True
        return dict(z_m=stage.position.z)
    finally:
        stage.absolute_move(StagePosition(a=angle))
        mag.value=old
        m.optics.intensity=initial
